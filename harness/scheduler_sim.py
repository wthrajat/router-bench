"""The runtime's own Batcher under closed-loop load on a virtual clock (no threads, no sleeps).

Isolates the queueing rule from HTTP, rendering and the GPU. The runtime's real `take()` and
`passes()` choose every batch; time advances by pass durations measured in round 2's records:
- forward time per pass by rows (1, 2, 4, and one long prompt), after taking out the heads,
- each request's head (heads run one after another),
- the gap from a batch's last result to the next batch,
- a client's time from send to the batcher (HTTP + render + tokenize) and from result to the
  client (wake + answer), drawn from the measured distributions.
The design follows a reviewer agent's virtual-clock simulator; the calibration here is computed
from the records rather than typed in.

Policies: "theirs" (unchanged), "age_tie" and "sfq" (fair_queue.py), and "fifo" (no tenant
fairness: a reference for how much of the tail the fairness rule itself costs).
Scenarios: 16 random tenants (as the HTTP sweep), N tenants with one request each in flight,
and their bench's flood (one tenant, 128 clients, 4.9k tokens; one light tenant, 1.2k).

    python scheduler_sim.py RUNTIME OUT_JSON RUN_DIR [RUN_DIR ...]
"""
import collections
import gzip
import heapq
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys

RUNTIME, OUT, RUNS = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
sys.path.insert(0, str(RUNTIME))
spec = importlib.util.spec_from_file_location("service_orig", RUNTIME / "service_orig.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service_orig"] = service
spec.loader.exec_module(service)

import fair_queue  # noqa: E402

SECONDS, WARMUP, SEEDS = 30.0, 2.0, 5
PASS_GAP_S = 0.0025  # results more than this apart belong to different passes


class FifoBatcher(service.Batcher):
    """Every request is its own tenant, so the batch is taken in arrival order."""

    def submit(self, tenant, ids, admitted=False, head=None, key=None):
        self.sequence = getattr(self, "sequence", 0) + 1
        return super().submit(f"request-{self.sequence:012d}", ids, admitted, head, key)


POLICIES = {"theirs": service.Batcher, "age_tie": fair_queue.age_tie_batcher_class(service),
            "sfq": fair_queue.sfq_batcher_class(service), "fifo": FifoBatcher}


# --------------------------------------------------------------------------- calibration


def record_files(arm):
    return [path for run in RUNS for prompt in ("1k", "4k")
            for path in sorted((run / "sweep/records").glob(f"{arm}_{prompt}_c*_p*.json.gz"))]


def answered(path):
    return [r for r in json.load(gzip.open(path, "rt"))
            if r["status"] == 200 and r.get("bench") and r["bench"].get("result_set")]


def records(arm, prompt):
    return [r for path in record_files(arm) if f"_{prompt}_c" in path.name for r in answered(path)]


def passes_of(batch_rows):
    """The batch's passes as the runtime cuts them (its own `passes()` on the members' lengths),
    each matched to the members whose results came first, in pass order."""
    jobs = [service.Job("t", [0] * r["tokens"], None, 0.0) for r in batch_rows]
    ordered = sorted(batch_rows, key=lambda r: r["bench"]["result_set"])
    groups, taken = [], 0
    for group in service.passes(jobs):
        groups.append(ordered[taken:taken + len(group)])
        taken += len(group)
    return groups


def pass_rows(group):
    width = service.padded_width(max(r["tokens"] for r in group))
    filled = 1 << (len(group) - 1).bit_length()
    rows = filled if filled * width <= service.FILL_ROWS_TOKENS else len(group)
    return ("long" if width > 4096 else rows), width


def calibrate(arm):
    head_spacing, durations, gaps, rows = [], collections.defaultdict(list), [], []
    for path in record_files(arm):  # one server's clock per file
        mine = answered(path)
        rows += mine
        batches = collections.defaultdict(list)
        for row in mine:
            batches[row["bench"]["batch_start"]].append(row)
        starts = sorted(batches)
        for index, start in enumerate(starts):
            members = batches[start]
            if len(members) != members[0]["bench"]["batch_size"]:
                continue  # a member failed or fell outside the window
            previous = start
            for group in passes_of(members):
                stamps = [r["bench"]["result_set"] for r in group]
                head_spacing += [b - a for a, b in zip(stamps, stamps[1:])]
                durations[pass_rows(group)[0]].append((max(stamps) - previous, len(group)))
                previous = max(stamps)
            if index + 1 < len(starts) and 0 <= starts[index + 1] - previous < 0.002:
                gaps.append(starts[index + 1] - previous)
    head_s = statistics.median(head_spacing)
    forward_s = {key: statistics.median(d - n * head_s for d, n in values) for key, values in durations.items()}
    pre = [r["bench"]["submitted"] - r["sent"] for r in rows]
    post = [r["received"] - r["bench"]["result_set"] for r in rows]
    return {"head_ms": round(head_s * 1000, 3), "forward_ms": {str(k): round(v * 1000, 2) for k, v in forward_s.items()},
            "gap_ms": round(statistics.median(gaps) * 1000, 3) if gaps else 0.2,
            "pass_counts": {str(k): len(v) for k, v in durations.items()},
            "_pre": pre, "_post": post, "_head": head_s, "_forward": forward_s,
            "_gap": statistics.median(gaps) if gaps else 0.0002,
            "_tokens": {p: [r["tokens"] for r in records(arm, p)] for p in ("1k", "4k")}}


# --------------------------------------------------------------------------- simulation


def simulate(policy, cal, clients, seed):
    """clients: [{"group", "label", "tenants" (list to draw from)}]. Returns request rows."""
    now = [0.0]
    batcher = POLICIES[policy](None, clock=lambda: now[0])
    rng = random.Random(seed)
    for index, client in enumerate(clients):
        client["rng"] = random.Random(seed * 100_003 + index)
    events, sequence, waiting, rows = [], [0], {}, []
    end = WARMUP + SECONDS

    def send(index, at):
        client = clients[index]
        client["sent"] = at
        sequence[0] += 1
        heapq.heappush(events, (at + client["rng"].choice(cal["_pre"]), sequence[0], index))

    def arrive(index, at):
        now[0] = at
        client = clients[index]
        tenant = client["rng"].choice(client["tenants"])
        tokens = client["rng"].choice(cal["_tokens"][client["label"]])
        try:
            future = batcher.submit(tenant, [1] * tokens)
        except service.Busy:
            record(index, tenant, at + client["rng"].choice(cal["_post"]), "429")
            return
        waiting[future] = (index, tenant)

    def record(index, tenant, received, status):
        client = clients[index]
        rows.append({"group": client["group"], "tenant": tenant, "sent": client["sent"],
                     "ms": (received - client["sent"]) * 1000, "status": status})
        send(index, received)

    def complete(future, at, status):
        index, tenant = waiting.pop(future)
        record(index, tenant, at + clients[index]["rng"].choice(cal["_post"]), status)

    for index in range(len(clients)):
        send(index, rng.random() * 0.005)
    free_at = 0.0
    while True:
        while events and events[0][0] <= free_at:
            at, _, index = heapq.heappop(events)
            arrive(index, at)
        if not batcher.queued:
            if not events or events[0][0] > end:
                break
            at, _, index = heapq.heappop(events)
            arrive(index, at)
            free_at = max(free_at, at)
            continue
        if free_at > end:
            break
        now[0] = free_at
        batch = batcher.take()
        for future in [f for f in waiting if f.done()]:  # expired in the queue: 503
            complete(future, free_at, "503")
        clock = free_at
        for group in service.passes(batch):
            width = service.padded_width(max(len(job.ids) for job in group))
            filled = 1 << (len(group) - 1).bit_length()
            rows_in_pass = filled if filled * width <= service.FILL_ROWS_TOKENS else len(group)
            clock += forward_time(cal, "long" if width > 4096 else rows_in_pass)
            for job in group:
                clock += cal["_head"]
                job.future.set_result(None)
                complete(job.future, clock, "ok")
        free_at = clock + cal["_gap"]
    return [row for row in rows if WARMUP <= row["sent"] <= end]


def forward_time(cal, key):
    """Measured forward time for a pass of `key` rows, or the nearest measured row count."""
    table = cal["_forward"]
    if key in table:
        return table[key]
    counts = sorted(k for k in table if k != "long")
    return table[min(counts, key=lambda count: abs(count - key))]


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def summarize(rows, group="all"):
    mine = [r for r in rows if r["group"] == group]
    ok = [r["ms"] for r in mine if r["status"] == "ok"]
    if not ok:
        return {"ok": 0, "attempts": len(mine)}
    per_tenant = collections.Counter(r["tenant"] for r in mine if r["status"] == "ok")
    tenants = {r["tenant"] for r in mine}
    return {"rps": round(len(ok) / SECONDS, 1), "p50": round(pct(ok, 50), 1), "p99": round(pct(ok, 99), 1),
            "mean": round(statistics.mean(ok), 1),
            "within_300ms_pct": round(100 * sum(1 for ms in ok if ms <= 300) / len(mine), 1),
            "503": sum(1 for r in mine if r["status"] == "503"), "429": sum(1 for r in mine if r["status"] == "429"),
            "tenants_never_served": sorted(t for t in tenants if per_tenant[t] == 0),
            "served_per_tenant_min_max": [min(per_tenant.get(t, 0) for t in tenants), max(per_tenant.values())]}


def over_seeds(policy, cal, make_clients, group="all"):
    runs = [summarize(simulate(policy, cal, make_clients(), seed), group) for seed in range(SEEDS)]
    numeric = [k for k, v in runs[0].items() if isinstance(v, (int, float))]
    out = {k: round(statistics.mean(r[k] for r in runs if k in r), 1) for k in numeric}
    out["p99_seed_range"] = [min(r.get("p99", 0) for r in runs), max(r.get("p99", 0) for r in runs)]
    out["tenants_never_served"] = sorted({t for r in runs for t in r.get("tenants_never_served", [])})
    out["served_per_tenant_min_max"] = [min(r.get("served_per_tenant_min_max", [0, 0])[0] for r in runs),
                                        max(r.get("served_per_tenant_min_max", [0, 0])[1] for r in runs)]
    return out


def random_clients(count, label, tenants):
    return lambda: [{"group": "all", "label": label, "tenants": tenants} for _ in range(count)]


def pinned_clients(count, label):
    return lambda: [{"group": "all", "label": label, "tenants": [f"tenant-{i:02d}"]} for i in range(count)]


def flood_clients(with_light=True):
    heavy = [{"group": "heavy", "label": "4k", "tenants": ["tenant-00"]} for _ in range(128)]
    light = [{"group": "light", "label": "1k", "tenants": ["tenant-15"]}] if with_light else []
    return lambda: heavy + light


def measured(arm, prompt, concurrency):
    """Pooled client latency of the round 2 records at one point, for the validation table."""
    latencies = []
    for run in RUNS:
        for path in (run / "sweep/records").glob(f"{arm}_{prompt}_c{concurrency}_p*.json.gz"):
            latencies += [(r["received"] - r["sent"]) * 1000 for r in json.load(gzip.open(path, "rt"))
                          if r["status"] == 200 and r["in_window"]]
    return {"p50": round(pct(latencies, 50), 1), "p99": round(pct(latencies, 99), 1)} if latencies else None


def main():
    sixteen = [f"tenant-{i:02d}" for i in range(16)]
    report = {"calibration": {}, "validation": {}, "random16": {}, "pinned": {}, "flood": {}}
    for arm in ("baseline", "full"):
        cal = calibrate(arm)
        report["calibration"][arm] = {k: v for k, v in cal.items() if not k.startswith("_")}
        print(arm, report["calibration"][arm], flush=True)
        for prompt, concurrency in (("1k", 8), ("1k", 12), ("1k", 16), ("1k", 24), ("4k", 16)):
            key = f"{arm}/{prompt}/c{concurrency}"
            report["validation"][key] = {"measured": measured(arm, prompt, concurrency),
                                         "sim_theirs": over_seeds("theirs", cal, random_clients(concurrency, prompt, sixteen))}
            for policy in POLICIES:
                report["random16"][f"{key}/{policy}"] = over_seeds(policy, cal, random_clients(concurrency, prompt, sixteen))
                print(key, policy, report["random16"][f"{key}/{policy}"], flush=True)
            print(key, "VALIDATION", report["validation"][key]["measured"],
                  {k: report["validation"][key]["sim_theirs"][k] for k in ("p50", "p99")}, flush=True)
        for count in (8, 16, 24):
            for policy in POLICIES:
                key = f"{arm}/1k/pinned{count}/{policy}"
                report["pinned"][key] = over_seeds(policy, cal, pinned_clients(count, "1k"))
                print(key, report["pinned"][key], flush=True)
        for policy in POLICIES:
            key = f"{arm}/flood/{policy}"
            report["flood"][key] = {"light_alone": over_seeds(policy, cal, lambda: [
                                        {"group": "light", "label": "1k", "tenants": ["tenant-15"]}], "light"),
                                    "light_during_flood": over_seeds(policy, cal, flood_clients(), "light"),
                                    "heavy": over_seeds(policy, cal, flood_clients(), "heavy")}
            print(key, report["flood"][key], flush=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
