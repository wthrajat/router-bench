"""Aggregate the repeat runs: per GPU, shape and variant, the spread across fresh containers.

    python summarize_repeats.py RESULTS_DIR STAMP_PREFIX
"""
import json
from pathlib import Path
import statistics
import sys

RESULTS = Path(sys.argv[1])
PREFIX = sys.argv[2]


def load(run, name):
    path = run / name
    return json.loads(path.read_text()) if path.exists() else None


def main():
    for gpu in ("h100", "b300"):
        runs = sorted(p for p in RESULTS.glob(f"{PREFIX}*repeat_{gpu}-r*") if p.is_dir())
        if not runs:
            continue
        print(f"===== {gpu}: {len(runs)} containers")
        rows = {}
        for run in runs:
            profile = load(run, "profile_repeat/profile.json")
            bench = load(run, "forward_bench.json")
            summary = load(run, "summary.json") or {}
            identity = summary.get("env", {}).get("nvml", {}).get("identity", {})
            probe = (profile or {}).get("launch_probe", {}).get("us_per_launch_torch_add")
            if bench:
                their = {f"{r['batch']}x{r['tokens']}": r["p50_ms"] for r in bench["rows"]}
                print(f"  {run.name[-3:]} {identity.get('uuid', '?')[-8:]} probe {probe and round(probe, 1)} us; "
                      f"their forward_bench p50: 1x128 {their.get('1x128')} 1x1024 {their.get('1x1024')} "
                      f"1x4096 {their.get('1x4096')} 1x8192 {their.get('1x8192')}")
            for shape, entry in (profile or {}).get("shapes", {}).items():
                for name, stats in entry["variants"].items():
                    rows.setdefault((shape, name), []).append(
                        (stats["median_ms"], stats.get("energy", {}).get("joules_per_call")))
        for (shape, name), values in sorted(rows.items()):
            if name == "baseline":
                continue
            base = rows.get((shape, "baseline"), [])
            ratios = [b[0] / v[0] for b, v in zip(base, values)]
            energy = [b[1] / v[1] for b, v in zip(base, values) if b[1] and v[1]]
            print(f"  {shape:8s} {name:36s} baseline {statistics.median(b[0] for b in base):7.2f} ms -> "
                  f"{statistics.median(v[0] for v in values):7.2f} ms | speedup median {statistics.median(ratios):.2f}x "
                  f"[{min(ratios):.2f}-{max(ratios):.2f}] | energy saving median "
                  f"{statistics.median(energy) if energy else float('nan'):.2f}x")


if __name__ == "__main__":
    main()
