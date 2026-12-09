"""Load the router enough to matter, with the router's own bench client, and keep every latency.

    python live_load.py HTTP_BENCH RUNTIME OUT [SCALE]

Why: in this container one http_bench.py client process tops out near 50-60 requests/s, below
what the server can answer, so the server barely batches; and its levels have 64 requests, so
"p99" is the second-slowest request. Here:
- service.py starts exactly as http_bench.py starts it (same args, env, bundles, port), pinned
  to CPUs 0-7: router-1's production allocation of 8 CPUs.
- the client is http_bench.py's own `run` (same request body, prompts and httpx settings), in
  CLIENTS processes pinned to the CPUs after 7, so the server's 8 are its own.
- each latency list is kept by wrapping http_bench's own `pct` (it receives the full list).

Tests, ~1.2k-token prompts (http_bench's 1150 words) unless named:
- tails: random workspaces at concurrency 1, 8, 16, 32 with many requests per level;
- tiebreak: 16 workspaces, each keeping one request in flight, 15 s per pass.
"""

import asyncio
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

SERVER_CPUS = set(range(8))
CLIENTS = 4


def load_bench(bench_path, runtime, out):
    sys.argv = [str(bench_path), str(runtime), str(out)]  # http_bench reads RUNTIME and OUT at import
    spec = importlib.util.spec_from_file_location("http_bench", bench_path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


def client_cpus():
    return sorted(set(os.sched_getaffinity(0)) - SERVER_CPUS) or sorted(os.sched_getaffinity(0))


def client_job(args):
    """One client process: http_bench.run with this share of the concurrency; returns raw latencies."""
    bench_path, runtime, out, index, routers, words, concurrency, total, seconds, filters = args
    cpus = client_cpus()
    os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    bench = load_bench(bench_path, runtime, out)
    import httpx

    kept = []
    original_pct = bench.pct

    def keeping_pct(values, p):
        if not kept or kept[-1] is not values:
            kept.append(values)
        return original_pct(values, p)

    bench.pct = keeping_pct

    async def go():
        rng = random.Random(index)
        limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
        async with httpx.AsyncClient(limits=limits) as client:
            if filters is None:
                if seconds:
                    stop = asyncio.Event()
                    task = asyncio.create_task(bench.run(client, routers, words, concurrency, 0, rng, stop=stop))
                    await asyncio.sleep(seconds)
                    stop.set()
                    return [await task]
                return [await bench.run(client, routers, words, concurrency, total, rng)]
            stop = asyncio.Event()
            tasks = [asyncio.create_task(bench.run(client, routers, words, 1, 0, rng, tenant_filter=f, stop=stop))
                     for f in filters]
            await asyncio.sleep(seconds)
            stop.set()
            return [await task for task in tasks]

    started = time.perf_counter()
    results = asyncio.run(go())
    wall = time.perf_counter() - started
    # Raw latencies only for a single run per process (tails); with several concurrent runs
    # (tiebreak) only the counts are used, since pct is shared by those runs.
    single = filters is None and results[0]["requests"]
    latencies = [list(kept[-1])] if single else [[] for _ in results]
    return {"results": results, "latencies": latencies, "wall": wall}


def pooled(jobs, bench):
    values = sorted(v for job in jobs for lat in job["latencies"] for v in lat)
    errors = {}
    for job in jobs:
        for result in job["results"]:
            for code, count in result["errors"].items():
                errors[code] = errors.get(code, 0) + count
    wall = max(job["wall"] for job in jobs)
    row = {"requests": len(values), "errors": errors, "rps": round(len(values) / wall, 1)}
    for p in (50, 90, 99, 99.9):
        row[f"p{p}_ms"] = round(bench.pct(values, p), 1) if values else None
    row["max_ms"] = round(values[-1], 1) if values else None
    return row


def main():
    bench_path, runtime, out = (Path(arg) for arg in sys.argv[1:4])
    scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    out.mkdir(parents=True, exist_ok=True)
    bench = load_bench(bench_path, runtime, out)
    import httpx

    routers = bench.make_bundles(out / "bundles")
    env = dict(os.environ, HF_HOME=str(Path.home() / "hf"))
    log = open(out / "service.log", "w")
    process = subprocess.Popen([sys.executable, str(runtime / "service.py"), "--port", str(bench.PORT),
                                "--backbone-file", str(runtime / "backbone.json"), "--local-bundles",
                                str(out / "bundles")],
                               env=env, stdout=log, stderr=subprocess.STDOUT,
                               preexec_fn=lambda: os.sched_setaffinity(0, SERVER_CPUS))
    report = {"server_cpus": sorted(SERVER_CPUS), "client_cpus": client_cpus(), "clients": CLIENTS}
    try:
        started = time.time()
        while True:
            try:
                if httpx.get(f"http://127.0.0.1:{bench.PORT}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if process.poll() is not None or time.time() - started > 900:
                raise SystemExit("service did not start; see service.log")
            time.sleep(2)
        report["ready_seconds"] = round(time.time() - started)
        report["server_affinity"] = sorted(os.sched_getaffinity(process.pid))
        print(json.dumps({"ready": report["ready_seconds"], "server_affinity": report["server_affinity"]}), flush=True)

        def fan_out(words, concurrency, total=0, seconds=0, filters=None):
            shares = [concurrency // CLIENTS + (1 if i < concurrency % CLIENTS else 0) for i in range(CLIENTS)]
            jobs = []
            for i, share in enumerate(shares):
                if filters is not None:
                    part = filters[i::CLIENTS]
                    if part:
                        jobs.append((bench_path, runtime, out, i, routers, words, len(part), 0, seconds, part))
                elif share:
                    jobs.append((bench_path, runtime, out, i, routers, words, share,
                                 max(1, round(total * share / concurrency)), seconds, None))
            with multiprocessing.get_context("spawn").Pool(len(jobs)) as pool:
                return pool.map(client_job, jobs)

        # Warm: every router version once (all 64 heads loaded), then http_bench's own warm-up.
        for ws, vid, cands in routers:
            body = {"model": f"{ws}/{vid}", "state": bench.prompt(random.Random(0), 1150),
                    "questions": {"model": {"type": "choice", "criteria": {c: None for c in cands}}}}
            httpx.post(f"http://127.0.0.1:{bench.PORT}/v1/systemone", json=body, timeout=30)
        fan_out(1150, 8, total=64)

        report["tails"] = []
        for concurrency, total in ((1, 400), (8, 2400), (16, 3200), (32, 3200)):
            row = pooled(fan_out(1150, concurrency, total=round(total * scale)), bench)
            row["concurrency"] = concurrency
            report["tails"].append(row)
            print(json.dumps(row), flush=True)

        workspaces = sorted({ws for ws, _, _ in routers})
        filters = [[r for r in routers if r[0] == ws] for ws in workspaces]
        report["tiebreak"] = []
        for number in range(2):
            jobs = fan_out(1150, 16, seconds=15, filters=filters)
            answered = {}
            for i, job in enumerate(jobs):
                for f, result in zip(filters[i::CLIENTS], job["results"]):
                    answered[workspaces.index(f[0][0])] = {"answered": result["requests"], "errors": result["errors"]}
            rows = [answered[index] for index in range(len(workspaces))]
            report["tiebreak"].append(rows)
            print(json.dumps({"tiebreak_pass": number, "answered": [r["answered"] for r in rows],
                              "errors": [sum(r["errors"].values()) for r in rows]}), flush=True)
        (out / "results.json").write_text(json.dumps(report, indent=1))
    finally:
        process.terminate()
        process.wait(30)


if __name__ == "__main__":
    main()
