"""Closed-loop HTTP sweep of the router runtime, several arms side by side on one host.

Each arm is one server process (their service through our wrapper, ROUTER_VARIANT set,
ROUTER_STAGE_TIMES on), started one after another on its own port, all sharing the GPU.
Only one arm is under load at a time. The routers and prompts are their http_bench's: 64
router versions (16 tenants x 4) and prompts of 1,150 or 4,600 words (about 1.2k and 4.9k
tokens).

Before measuring, every arm answers one request per router version, so no head loads
while measuring (checked with the runtime's own head-load counter). Then, for each pass,
prompt size and concurrency, every arm runs `ramp + seconds` of closed-loop load, with the
arm order rotating from one point to the next. Per point: client latency percentiles, each
request's server stages (stage_times.py), CPU time per server thread (Linux /proc), the
client's own CPU use, and the runtime's batch counters.

    python http_sweep.py RUNTIME OUT_DIR [--arms baseline,full,stub] [--passes 2] ...
"""
import argparse
import asyncio
import collections
import gzip
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import time

import httpx

FULL = "nomask,lastlayer,fusedconv,graphs"
# arm -> (ROUTER_VARIANT, extra server environment)
ARMS = {"baseline": ("", {}), "full": (FULL, {}), "stub": ("stub", {}),
        "baseline_sfq": ("", {"ROUTER_SCHEDULER": "sfq"}), "full_sfq": (FULL, {"ROUTER_SCHEDULER": "sfq"}),
        "baseline_age": ("", {"ROUTER_SCHEDULER": "age_tie"})}
RANDOM_TENANTS = 16  # random mode draws from the first 16 tenants, as their bench does
PROMPTS = {"1k": 1150, "4k": 4600}
FIRST_PORT = 8031
STAGES = ("before_prepare", "prepare", "to_queue", "queue", "gpu", "wake", "reply")
SLOS_MS = {"300ms": 300.0,  # the SDK's timeout (their PR #193)
           "170ms": 170.0}  # what is left of it after the EU placement's worst network hop (130 ms)
STOP_AFTER_P99_MS = 900.0  # an arm stops climbing a prompt's levels once its p99 passes this


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", default="baseline,full,stub")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--ramp", type=float, default=2.0)
    parser.add_argument("--c1k", default="1,4,8,12,16,24,32,64")
    parser.add_argument("--c4k", default="1,16")
    parser.add_argument("--c1k-pinned", default="",
                        help="1k levels where client i always sends for tenant i (one request in flight each)")
    parser.add_argument("--server-args", default="", help="extra service flags, e.g. for a CPU run")
    parser.add_argument("--startup-timeout", type=float, default=1500.0)
    parser.add_argument("--budget-seconds", type=float, default=0.0, help="stop starting new points after this")
    parser.add_argument("--profile-arm", help="run this arm under the yappi profiler (test only)")
    parser.add_argument("--httpx-check", type=int, default=32,
                        help="also drive each arm with httpx, as their http_bench does, at this 1k concurrency (0: off)")
    return parser.parse_args()


def levels(text):
    return [int(part) for part in text.split(",") if part.strip()]


def load_their_bench(runtime):
    """Their bench module, for its bundles and prompts (it reads RUNTIME and OUT from argv)."""
    spec = importlib.util.spec_from_file_location("their_http_bench", runtime / "bench/http_bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- servers


def start_server(args, name, port, bundles):
    variant, extra = ARMS[name]
    env = dict(os.environ, ROUTER_VARIANT=variant, ROUTER_STAGE_TIMES="1",
               HF_HOME=os.environ.get("HF_HOME", str(Path.home() / "hf")), **extra)
    if name == args.profile_arm:
        env["ROUTER_PROFILE"] = str(args.out / f"profile_{name}")
    command = [sys.executable, str(args.runtime / "service.py"), "--port", str(port),
               "--backbone-file", str(args.runtime / "backbone.json"), "--local-bundles", str(bundles),
               *args.server_args.split()]
    log = open(args.out / f"service_{name}.log", "w")
    started = time.time()
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    wait_healthy(port, process, args.startup_timeout, name)
    return {"name": name, "port": port, "process": process, "startup_s": round(time.time() - started, 1),
            "captures_at_ready": graph_captures(args.out, name)}


def wait_healthy(port, process, timeout, name):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if process.poll() is not None:
            raise SystemExit(f"{name} server exited during startup; see service_{name}.log")
        time.sleep(2)
    raise SystemExit(f"{name} server not healthy after {timeout:.0f}s")


def stop_server(server):
    server["process"].terminate()
    try:
        server["process"].wait(120)  # the profiler saves its stats at exit
    except subprocess.TimeoutExpired:
        server["process"].kill()


def metrics(port):
    """The runtime's /metrics counters as {name{labels}: value}."""
    text = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=10).text
    values = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            values[name] = float(value)
    return values


def thread_cpu_seconds(pid):
    """CPU seconds (user + system) per native thread id, from Linux /proc; {} elsewhere."""
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.exists():
        return {}
    tick = os.sysconf("SC_CLK_TCK")
    seconds = {}
    for task in task_dir.iterdir():
        try:
            stat = (task / "stat").read_text()
        except OSError:
            continue  # the thread ended
        fields = stat[stat.rindex(")") + 2:].split()  # fields from 3 (state) on
        seconds[int(task.name)] = (int(fields[11]) + int(fields[12])) / tick  # utime, stime
    return seconds


def process_cpu_seconds(pid):
    """The whole process's CPU seconds from /proc/<pid>/stat (cross-check for the thread sum)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rindex(")") + 2:].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def container_cpu_seconds():
    """The container's CPU seconds from its cgroup (v2, then v1), or None."""
    try:
        for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1]) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(Path("/sys/fs/cgroup/cpuacct/cpuacct.usage").read_text()) / 1e9
    except (OSError, ValueError):
        return None


def client_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


# --------------------------------------------------------------------------- load


def request_body(router, messages):
    workspace, version, candidates = router
    return {"model": f"{workspace}/{version}", "state": messages,
            "questions": {"model": {"type": "choice", "criteria": {c: None for c in candidates}}}}


class Connection:
    """One keep-alive HTTP/1.1 connection with a minimal client. httpx saturated a CPU core
    at about 250 req/s in a local test and inflated the latencies it measured; this costs
    a small fraction of that per request. The server always sends content-length."""

    def __init__(self, port):
        self.port, self.reader, self.writer = port, None, None

    async def post(self, path, body):
        if self.writer is None:
            self.reader, self.writer = await asyncio.open_connection("127.0.0.1", self.port)
        head = (f"POST {path} HTTP/1.1\r\nhost: 127.0.0.1\r\ncontent-type: application/json\r\n"
                f"content-length: {len(body)}\r\n\r\n").encode()
        self.writer.write(head + body)
        await self.writer.drain()
        status = int((await self.reader.readline()).split()[1])
        length, close = 0, False
        while (line := await self.reader.readline()) not in (b"\r\n", b""):
            name, _, value = line.decode("latin-1").partition(":")
            name, value = name.strip().lower(), value.strip().lower()
            length = int(value) if name == "content-length" else length
            close = close or (name == "connection" and value == "close")
        payload = await self.reader.readexactly(length)
        if close:
            self.close()
        return status, payload

    def close(self):
        if self.writer is not None:
            self.writer.close()
        self.reader = self.writer = None


async def send(connection, body):
    encoded = json.dumps(body).encode()
    sent = time.perf_counter()
    try:
        status, payload = await asyncio.wait_for(connection.post("/v1/systemone", encoded), timeout=60)
        data = json.loads(payload) if status == 200 else None
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, ValueError, IndexError) as exc:
        connection.close()
        status, data = type(exc).__name__, None
    received = time.perf_counter()
    record = {"sent": sent, "received": received, "status": status}
    if data is not None:
        record["tokens"] = data["usage"]["input_tokens"]
        record["bench"] = data.get("bench")
    return record


async def closed_loop(port, routers, prompts, concurrency, ramp, seconds, seed, pinned=False):
    """`concurrency` clients, each on its own connection, each sending its next request when
    the last one returns. Pinned: client i sends only for tenant i (any of its versions)."""
    by_tenant = collections.defaultdict(list)
    for router in routers:
        by_tenant[router[0]].append(router)
    tenants = sorted(by_tenant)
    start = time.perf_counter()
    measure_from, stop_at = start + ramp, start + ramp + seconds
    records = []

    async def worker(index):
        rng, connection = random.Random(seed * 1000 + index), Connection(port)
        choices = by_tenant[tenants[index % len(tenants)]] if pinned else routers
        try:
            while time.perf_counter() < stop_at:
                router = rng.choice(choices)
                record = await send(connection, request_body(router, rng.choice(prompts)))
                record["tenant"] = tenants.index(router[0])
                record["in_window"] = record["sent"] >= measure_from
                records.append(record)
                if not isinstance(record["status"], int):
                    await asyncio.sleep(0.05)  # a refused or broken connection: don't spin
        finally:
            connection.close()

    await asyncio.gather(*(worker(index) for index in range(concurrency)))
    return records, measure_from, stop_at


async def httpx_closed_loop(port, routers, prompts, concurrency, ramp, seconds, seed):
    """The same closed loop through httpx.AsyncClient, as their http_bench sends requests."""
    start = time.perf_counter()
    measure_from, stop_at = start + ramp, start + ramp + seconds
    records = []
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(limits=limits) as client:
        async def worker(index):
            rng = random.Random(seed * 1000 + index)
            while time.perf_counter() < stop_at:
                body = request_body(rng.choice(routers), rng.choice(prompts))
                sent = time.perf_counter()
                try:
                    response = await client.post(f"http://127.0.0.1:{port}/v1/systemone", json=body, timeout=60)
                    status, data = response.status_code, (response.json() if response.status_code == 200 else {})
                except httpx.HTTPError as exc:
                    status, data = type(exc).__name__, {}
                records.append({"sent": sent, "received": time.perf_counter(), "status": status,
                                "tokens": data.get("usage", {}).get("input_tokens"), "bench": data.get("bench"),
                                "in_window": sent >= measure_from})
                if not isinstance(status, int):
                    await asyncio.sleep(0.05)

        await asyncio.gather(*(worker(index) for index in range(concurrency)))
    return records, measure_from, stop_at


async def warm_heads(port, routers, prompts):
    """One request per router version, one at a time: loads every head before measuring."""
    connection = Connection(port)
    first = [await send(connection, request_body(router, prompts[0])) for router in routers]
    connection.close()
    latencies = [(r["received"] - r["sent"]) * 1000 for r in first if r["status"] == 200]
    errors = sum(1 for r in first if r["status"] != 200)
    return {"first_request_ms": percentiles(latencies), "errors": errors}


async def measure_point(server, routers, prompts, concurrency, args, seed, loop=closed_loop, pinned=False):
    pid, port = server["process"].pid, server["port"]
    before = counters(pid, port)
    extra = {"pinned": True} if pinned else {}
    records, measure_from, stop_at = await loop(port, routers, prompts, concurrency, args.ramp, args.seconds, seed,
                                                **extra)
    after = counters(pid, port)
    return records, summarize_point(records, before, after, measure_from, stop_at)


def counters(pid, port):
    return {"metrics": metrics(port), "threads": thread_cpu_seconds(pid), "process": process_cpu_seconds(pid),
            "container": container_cpu_seconds(), "client": client_cpu_seconds(), "wall": time.perf_counter()}


# --------------------------------------------------------------------------- summaries


def pct(values, p):
    """Nearest rank, as their http_bench computes it."""
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def percentiles(values):
    if not values:
        return None
    return {"n": len(values), "p50": round(pct(values, 50), 2), "p90": round(pct(values, 90), 2),
            "p99": round(pct(values, 99), 2), "max": round(max(values), 2), "mean": round(statistics.mean(values), 2)}


def stages(record):
    bench = record.get("bench") or {}
    marks = [record["sent"], bench.get("prepare_start"), bench.get("prepare_end"), bench.get("submitted"),
             bench.get("batch_start"), bench.get("result_set"), bench.get("finish_start"), record["received"]]
    if any(mark is None for mark in marks):
        return None
    return {name: (later - earlier) * 1000 for name, earlier, later in zip(STAGES, marks, marks[1:])}


def stage_summary(records):
    rows = [row for row in map(stages, records) if row is not None]
    if not rows:
        return None
    summary = {name: percentiles([row[name] for row in rows]) for name in STAGES}
    summary["rows_without_all_stamps"] = len(records) - len(rows)
    summary["negative_stages"] = sum(1 for row in rows for value in row.values() if value < -0.05)
    # The stages of the slowest 1% of requests: where the tail comes from.
    total = sorted(rows, key=lambda row: sum(row.values()))
    tail = total[-max(1, len(total) // 100):]
    summary["tail_1pct_mean_ms"] = {name: round(statistics.mean(row[name] for row in tail), 2) for name in STAGES}
    return summary


def cpu_by_thread_group(records, before, after, completed):
    """Server CPU per request, split into event loop, render threads, GPU thread and the rest."""
    if not before or not after or not completed:
        return None
    benches = [r["bench"] for r in records if r.get("bench")]
    groups = {"loop": {b["loop_tid"] for b in benches}, "gpu": {b["gpu_tid"] for b in benches},
              "render": {b["render_tid"] for b in benches}}
    totals = dict.fromkeys([*groups, "other"], 0.0)
    for tid, seconds in after.items():
        used = seconds - before.get(tid, 0.0)
        group = next((name for name, members in groups.items() if tid in members), "other")
        totals[group] += used
    per_request = {name: round(1000 * used / completed, 3) for name, used in totals.items()}
    # The GPU thread busy-waits in torch.cuda.synchronize, so its CPU follows GPU time;
    # the front end is the event loop plus the render threads.
    per_request["front_end"] = round(per_request["loop"] + per_request["render"], 3)
    per_request["total"] = round(sum(totals.values()) * 1000 / completed, 3)
    return per_request


def summarize_point(records, before, after, measure_from, stop_at):
    window = [r for r in records if r["in_window"]]
    ok = [r for r in window if r["status"] == 200]
    completed_in_window = sum(1 for r in records if r["status"] == 200 and measure_from <= r["received"] <= stop_at)
    errors = {}
    for record in window:
        if record["status"] != 200:
            errors[str(record["status"])] = errors.get(str(record["status"]), 0) + 1
    delta = {name: after["metrics"].get(name, 0.0) - before["metrics"].get(name, 0.0) for name in after["metrics"]}
    wall = after["wall"] - before["wall"]
    completed = sum(1 for r in records if r["status"] == 200)
    return {
        "requests": len(ok), "errors": errors, "rps": round(completed_in_window / (stop_at - measure_from), 2),
        "latency_ms": percentiles([(r["received"] - r["sent"]) * 1000 for r in ok]),
        "server_latency_ms": percentiles([1000 * (r["bench"]["finish_start"] - r["bench"]["submitted"])
                                          for r in ok if r.get("bench")]),
        "stages_ms": stage_summary(ok),
        "server_cpu_ms_per_request": cpu_by_thread_group(ok, before["threads"], after["threads"], completed),
        "server_cpu_cores": server_cores(before["threads"], after["threads"], wall),
        "server_process_cores": cores(before["process"], after["process"], wall),
        "container_cores": cores(before["container"], after["container"], wall),
        "client_cpu_cores": round((after["client"] - before["client"]) / wall, 3),
        "requests_per_batch": ratio(delta, "router_batched_requests_total", "router_batches_total"),
        "requests_per_pass": ratio(delta, "router_batched_requests_total", "router_forward_passes_total"),
        "head_loads": delta.get("router_head_loads_total"),
        "tokens_mean": round(statistics.mean(r["tokens"] for r in ok)) if ok else None,
        "per_tenant": per_tenant(window),
    }


def per_tenant(window):
    """Answered requests, errors and p99 per tenant index (who gets served, and how fast)."""
    table = {}
    for tenant in sorted({r["tenant"] for r in window if "tenant" in r}):
        mine = [r for r in window if r.get("tenant") == tenant]
        ok = [(r["received"] - r["sent"]) * 1000 for r in mine if r["status"] == 200]
        table[tenant] = {"ok": len(ok), "errors": len(mine) - len(ok), "p99": round(pct(ok, 99), 1) if ok else None}
    return table


def server_cores(before, after, wall):
    """Per-thread deltas, so a thread that ends between samples does not lower the total."""
    if not after:
        return None
    return round(sum(max(0.0, seconds - before.get(tid, 0.0)) for tid, seconds in after.items()) / wall, 3)


def cores(before, after, wall):
    return None if before is None or after is None else round((after - before) / wall, 3)


def ratio(delta, numerator, denominator):
    return round(delta[numerator] / delta[denominator], 3) if delta.get(denominator) else None


def slo_concurrency(points, arm, limit_ms):
    """The largest 1k concurrency whose pooled p99, and every lower level's, is within the limit
    with no errors. "all_measured_levels_passed" means the true limit may be higher."""
    measured = sorted({p["concurrency"] for p in points if p["arm"] == arm and p["prompt"] == "1k"})
    best = 0
    for concurrency in measured:
        latencies = pooled_latencies(points, arm, "1k", concurrency)
        errors = sum(sum(p["summary"]["errors"].values()) for p in points
                     if (p["arm"], p["prompt"], p["concurrency"]) == (arm, "1k", concurrency))
        if not latencies or errors or pct(latencies, 99) > limit_ms:
            return {"max_concurrency": best, "all_measured_levels_passed": False, "levels": measured}
        best = concurrency
    return {"max_concurrency": best, "all_measured_levels_passed": bool(measured), "levels": measured}


def p99_interval(latencies, rounds=1000):
    """95% bootstrap interval of the p99, resampling requests. Requests in one batch are not
    independent, so this is narrower than the truth; per-pass values sit next to it."""
    if len(latencies) < 100:
        return None
    rng = random.Random(0)
    estimates = sorted(pct(rng.choices(latencies, k=len(latencies)), 99) for _ in range(rounds))
    return [round(estimates[int(0.025 * rounds)], 1), round(estimates[int(0.975 * rounds)], 1)]


def pooled_latencies(points, arm, prompt, concurrency):
    return [value for p in points if (p["arm"], p["prompt"], p["concurrency"]) == (arm, prompt, concurrency)
            for value in p["_latencies"]]


def pooled_summary(points, arms):
    table = {}
    for arm in arms:
        for prompt in sorted({p["prompt"] for p in points}):  # 1k, 1k-httpx, 4k
            for concurrency in sorted({p["concurrency"] for p in points if p["prompt"] == prompt}):
                chosen = [p for p in points if (p["arm"], p["prompt"], p["concurrency"]) == (arm, prompt, concurrency)]
                if not chosen:
                    continue
                latencies = pooled_latencies(points, arm, prompt, concurrency)
                table[f"{arm}/{prompt}/c{concurrency}"] = {
                    "latency_ms": percentiles(latencies), "p99_ci95": p99_interval(latencies),
                    "rps_per_pass": [p["summary"]["rps"] for p in chosen],
                    "p99_per_pass": [p["summary"]["latency_ms"]["p99"] if p["summary"]["latency_ms"] else None
                                     for p in chosen]}
    slo = {name: {arm: slo_concurrency(points, arm, limit) for arm in arms} for name, limit in SLOS_MS.items()}
    return {"by_point": table, "max_concurrency_p99_within": slo}


# --------------------------------------------------------------------------- main


def environment():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "cpu_affinity": affinity, "httpx": httpx.__version__}


def save_point(out, point, records):
    with gzip.open(out / "records" / f"{point['arm']}_{point['prompt']}_c{point['concurrency']}_p{point['pass']}.json.gz",
                   "wt") as handle:
        json.dump(records, handle)
    with open(out / "points.jsonl", "a") as handle:
        handle.write(json.dumps({k: v for k, v in point.items() if not k.startswith("_")}) + "\n")
    summary = point["summary"]
    latency = summary["latency_ms"] or {}
    print(f"{point['arm']:>8} {point['prompt']} c={point['concurrency']:<3} pass {point['pass']}: "
          f"{summary['rps']:7.1f} req/s  p50 {latency.get('p50')}  p99 {latency.get('p99')}  "
          f"errors {summary['errors']}  head loads {summary['head_loads']}", flush=True)


async def sweep(args, servers, routers, prompts, points):
    started, index = time.time(), 0
    for server in servers:
        server["warm"] = await warm_heads(server["port"], routers, prompts["1k"])
        for label in PROMPTS:  # every shape and head path once more under some concurrency
            await closed_loop(server["port"], routers, prompts[label], 8, 0.0, 2.0, seed=99)
    plan = [(label, concurrency, "raw") for label, text in (("1k", args.c1k), ("4k", args.c4k))
            for concurrency in levels(text)]
    if args.httpx_check:
        plan.append(("1k", args.httpx_check, "httpx"))
    plan += [("1k", concurrency, "pinned") for concurrency in levels(args.c1k_pinned)]
    for pass_index in range(args.passes):
        stopped = set()  # (arm, prompt) pairs past STOP_AFTER_P99_MS in this pass
        for label, concurrency, client in plan:
            if args.budget_seconds and time.time() - started > args.budget_seconds:
                print("budget reached; stopping early", flush=True)
                return
            order = servers[index % len(servers):] + servers[:index % len(servers)]
            index += 1
            for server in order:
                prompt = label if client == "raw" else f"{label}-{client}"
                if server.get("dead") or (server["name"], prompt) in stopped:
                    continue
                seed = pass_index * 10_000 + concurrency * 10 + list(PROMPTS).index(label)  # same for every arm
                loop = httpx_closed_loop if client == "httpx" else closed_loop
                try:
                    chosen = routers if client == "pinned" else random_routers(routers)
                    records, summary = await measure_point(server, chosen, prompts[label], concurrency, args,
                                                           seed, loop, pinned=client == "pinned")
                except (httpx.HTTPError, OSError) as exc:  # the server died: keep the other arms going
                    server["dead"] = f"{type(exc).__name__} at {prompt} c={concurrency}: {exc}"[:300]
                    print(f"{server['name']} is dead: {server['dead']}", flush=True)
                    continue
                point = {"arm": server["name"], "prompt": prompt, "concurrency": concurrency,
                         "pass": pass_index, "client": client, "summary": summary,
                         "_latencies": [(r["received"] - r["sent"]) * 1000 for r in records
                                        if r["in_window"] and r["status"] == 200]}
                save_point(args.out, point, records)
                points.append(point)
                p99 = (summary["latency_ms"] or {}).get("p99")
                if p99 is None or p99 > STOP_AFTER_P99_MS:
                    stopped.add((server["name"], prompt))


def random_routers(routers):
    first = sorted({router[0] for router in routers})[:RANDOM_TENANTS]
    return [router for router in routers if router[0] in first]


def graph_captures(out, name):
    log = out / f"service_{name}.log"
    return log.read_text(errors="replace").count("graph_capture") if log.exists() else 0


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "records").mkdir(exist_ok=True)
    (args.out / "points.jsonl").write_text("")  # a rerun into the same folder starts clean
    arms = args.arms.split(",")
    their_bench = load_their_bench(args.runtime)
    pinned_max = max(levels(args.c1k_pinned), default=0)
    routers = their_bench.make_bundles(args.out / "bundles", tenants=max(RANDOM_TENANTS, pinned_max))
    rng = random.Random(0)
    prompts = {label: [their_bench.prompt(rng, words) for _ in range(128)] for label, words in PROMPTS.items()}
    servers, points = [], []
    try:
        for offset, name in enumerate(arms):
            servers.append(start_server(args, name, FIRST_PORT + offset, args.out / "bundles"))
            print(f"{name} ready in {servers[-1]['startup_s']}s", flush=True)
        asyncio.run(sweep(args, servers, routers, prompts, points))
    finally:
        report = {"environment": environment(), "arms": {name: list(ARMS[name]) for name in arms},
                  "config": {k: str(v) for k, v in vars(args).items()},
                  "servers": {s["name"]: server_report(args.out, s, points) for s in servers},
                  "pooled": pooled_summary(points, arms)}
        (args.out / "sweep.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report["pooled"]["max_concurrency_p99_within"]), flush=True)
        for server in servers:
            stop_server(server)


def server_report(out, server, points):
    mine = [p for p in points if p["arm"] == server["name"]]
    return {"startup_s": server["startup_s"], "warm": server.get("warm"), "dead": server.get("dead"),
            "head_loads_while_measuring": sum(p["summary"]["head_loads"] or 0 for p in mine),
            "graph_captures_while_serving": graph_captures(out, server["name"]) - server["captures_at_ready"]}


if __name__ == "__main__":
    main()
