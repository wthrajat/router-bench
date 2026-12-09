"""Round 2 summary across sweep containers: one table per GPU, each container shown on its own.

    python summarize_sweeps.py OUT_JSON RUN_DIR [RUN_DIR ...]

Each RUN_DIR is results/<run_id> with sweep/points.jsonl, sweep/sweep.json, forward_bench.json and
tokenize_cost.json. Prints Markdown tables and writes the same numbers as JSON.
"""
import json
from pathlib import Path
import sys

STAGES = ("before_prepare", "prepare", "to_queue", "queue", "gpu", "wake", "reply")


def load(run_dir):
    run_dir = Path(run_dir)
    sweep = run_dir / "sweep"
    points = [json.loads(line) for line in (sweep / "points.jsonl").read_text().splitlines() if line]
    report = json.loads((sweep / "sweep.json").read_text()) if (sweep / "sweep.json").exists() else {}
    extras = {}
    for name in ("forward_bench.json", "tokenize_cost.json"):
        path = run_dir / name
        extras[name] = json.loads(path.read_text()) if path.exists() else None
    gpu = "b300" if "b300" in run_dir.name else "h100" if "h100" in run_dir.name else "other"
    return {"run": run_dir.name, "gpu": gpu, "points": points, "report": report, **extras}


def by_point(run):
    return run["report"].get("pooled", {}).get("by_point", {})


def stage_medians(run, arm, prompt, concurrency):
    """Median of each stage's per-pass p50, and the per-pass tail-1% means, for one point."""
    chosen = [p for p in run["points"] if (p["arm"], p["prompt"], p["concurrency"]) == (arm, prompt, concurrency)]
    stages = [p["summary"]["stages_ms"] for p in chosen if p["summary"].get("stages_ms")]
    if not stages:
        return None
    p50 = {name: round(sum(s[name]["p50"] for s in stages) / len(stages), 2) for name in STAGES}
    tail = {name: round(sum(s["tail_1pct_mean_ms"][name] for s in stages) / len(stages), 1) for name in STAGES}
    cpu = [p["summary"]["server_cpu_ms_per_request"] for p in chosen if p["summary"].get("server_cpu_ms_per_request")]
    cpu_mean = {k: round(sum(c[k] for c in cpu) / len(cpu), 2) for k in cpu[0]} if cpu else None
    batch = [p["summary"]["requests_per_batch"] for p in chosen if p["summary"].get("requests_per_batch")]
    return {"stage_p50_ms": p50, "tail_1pct_ms": tail, "server_cpu_ms_per_request": cpu_mean,
            "requests_per_batch": round(sum(batch) / len(batch), 2) if batch else None,
            "dropped_rows": sum(s.get("rows_without_all_stamps", 0) for s in stages),
            "negative_stages": sum(s.get("negative_stages", 0) for s in stages)}


def curve_table(runs, prompt):
    arms = sorted({p["arm"] for run in runs for p in run["points"]}, key=["baseline", "full", "stub"].index)
    levels = sorted({p["concurrency"] for run in runs for p in run["points"] if p["prompt"] == prompt})
    lines = [f"| c | " + " | ".join(f"{arm} p50 / p99 ms, req/s" for arm in arms) + " |",
             "|---|" + "---|" * len(arms)]
    for concurrency in levels:
        cells = []
        for arm in arms:
            parts = []
            for run in runs:
                entry = by_point(run).get(f"{arm}/{prompt}/c{concurrency}")
                if entry and entry["latency_ms"]:
                    rps = sum(entry["rps_per_pass"]) / len(entry["rps_per_pass"])
                    parts.append(f"{entry['latency_ms']['p50']:.0f} / {entry['latency_ms']['p99']:.0f}, {rps:.0f}")
                else:
                    parts.append("-")
            cells.append("<br>".join(parts))
        lines.append(f"| {concurrency} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    out = Path(sys.argv[1])
    runs = [load(path) for path in sys.argv[2:]]
    summary = {}
    for gpu in sorted({run["gpu"] for run in runs}):
        group = [run for run in runs if run["gpu"] == gpu]
        print(f"\n## {gpu}: {', '.join(run['run'] for run in group)}\n")
        for prompt in ("1k", "4k", "1k-httpx"):
            print(f"### {prompt} (one line per container)\n\n{curve_table(group, prompt)}\n")
        entry = {}
        for run in group:
            report = run["report"]
            arms = list(report.get("arms", {}))
            levels_16 = {arm: stage_medians(run, arm, "1k", 16) for arm in arms}
            levels_1 = {arm: stage_medians(run, arm, "1k", 1) for arm in arms}
            entry[run["run"]] = {
                "slo": report.get("pooled", {}).get("max_concurrency_p99_within"),
                "servers": report.get("servers"),
                "environment": report.get("environment"),
                "forward_bench": run["forward_bench.json"], "tokenize_cost": run["tokenize_cost.json"],
                "c1_1k": levels_1, "c16_1k": levels_16,
                "httpx_vs_raw_c32": {arm: {"httpx": by_point(run).get(f"{arm}/1k-httpx/c32"),
                                           "raw": by_point(run).get(f"{arm}/1k/c32")} for arm in arms},
            }
            print(f"{run['run']}: SLO {json.dumps(entry[run['run']]['slo'])}")
            for arm in arms:
                print(f"  {arm} c=1  {json.dumps(levels_1[arm])}")
                print(f"  {arm} c=16 {json.dumps(levels_16[arm])}")
        summary[gpu] = entry
    out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
