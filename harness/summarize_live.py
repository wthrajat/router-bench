"""Summarize live_check runs (results/<run_id>/, fetched from the Volume) into one JSON report.

    python summarize_live.py OUT_JSON RUN_DIR [RUN_DIR ...]

Per host: their forward_bench p50 per shape for each version and change, parity and shape_check
outcomes, http_bench rows, and the tie-break answers per workspace. Across hosts: the median of
each host's main-to-fast ratio, with the range.
"""

import json
from pathlib import Path
import re
import statistics
import sys


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def forward_rows(run):
    out = {}
    for path in sorted(run.glob("forward_*.json")):
        data = load(path)
        label = path.stem.removeprefix("forward_")
        out[label] = {f"{row['batch']}x{row['tokens']}": row for row in data["rows"]}
        out[label]["_new_shape_first_ms"] = data.get("new_shape_first_ms")
        out[label]["_peak_mem_gib"] = data.get("peak_mem_gib")
    return out


def log_text(run, step):
    path = run / "logs" / f"{step}.log"
    return path.read_text(errors="replace") if path.exists() else ""


def parity(run, arm):
    text = log_text(run, f"parity_{arm}")
    ran = re.search(r"Ran (\d+) tests?", text)
    return {"ran": int(ran.group(1)) if ran else None, "ok": bool(re.search(r"^OK", text, re.M)),
            "failed": "FAILED" in text}


def shape_check(run, arm):
    lines = [json.loads(line) for line in log_text(run, f"shape_{arm}").splitlines() if line.startswith("{")]
    merged = {}
    for line in lines:
        merged.update(line)
    return {"warm_s": merged.get("warm_s"), "slow_passes": merged.get("slow_passes"),
            "distinct_shapes": merged.get("distinct_shapes")}


def http_runs(run):
    out = {}
    for path in sorted(run.glob("http_*/results.json")):
        data = load(path)
        rows = {f"{row['prompt']}_c{row['concurrency']}": {key: row[key] for key in
                                                          ("p50_ms", "p99_ms", "rps", "requests", "errors")}
                for row in data["http"]}
        fair = data.get("fairness", {})
        rows["fairness"] = {name: {key: fair.get(name, {}).get(key) for key in ("p50_ms", "p99_ms", "rps", "errors")}
                            for name in ("light_alone", "light_during_flood", "heavy_flood")}
        rows["startup_seconds"] = data.get("startup_seconds")
        out[path.parent.name.removeprefix("http_")] = rows
    return out


def tiebreak(run):
    out = {}
    for path in sorted(run.glob("tiebreak_*/results.json")):
        data = load(path)
        passes = data["passes"]
        out[path.parent.name.removeprefix("tiebreak_")] = {
            "answered_per_pass": [[row["answered"] for row in rows] for rows in passes],
            "errors_per_pass": [sum(sum(row["errors"].values()) for row in rows) for rows in passes],
            "workspaces_with_no_answers": [sum(1 for row in rows if row["answered"] == 0) for rows in passes],
        }
    return out


def ratio_summary(hosts, numerator, denominator):
    shapes = sorted({shape for host in hosts for shape in host["forward"].get(denominator, {})
                     if not shape.startswith("_")}, key=lambda s: tuple(int(x) for x in s.split("x")))
    table = {}
    for shape in shapes:
        ratios, before, after = [], [], []
        for host in hosts:
            forward = host["forward"]
            if shape in forward.get(numerator, {}) and shape in forward.get(denominator, {}):
                b, a = forward[numerator][shape]["p50_ms"], forward[denominator][shape]["p50_ms"]
                before.append(b)
                after.append(a)
                ratios.append(b / a)
        if ratios:
            table[shape] = {"before_ms_median": round(statistics.median(before), 2),
                            "after_ms_median": round(statistics.median(after), 2),
                            "speedup_median": round(statistics.median(ratios), 2),
                            "speedup_range": [round(min(ratios), 2), round(max(ratios), 2)], "hosts": len(ratios)}
    return table


def main():
    out_path = Path(sys.argv[1])
    hosts = []
    for run in (Path(arg) for arg in sys.argv[2:]):
        summary = load(run / "summary.json") or {}
        hosts.append({
            "run_id": run.name, "env": summary.get("env"),
            "steps": [(s["step"], s["exit"], s["seconds"]) for s in summary.get("steps", [])],
            "forward": forward_rows(run),
            "parity": {arm: parity(run, arm) for arm in ("main", "fast")},
            "shape_check": {arm: shape_check(run, arm) for arm in ("main", "fast")},
            "http": http_runs(run), "tiebreak": tiebreak(run),
        })
    report = {
        "hosts": hosts,
        "forward_main_vs_fast": ratio_summary(hosts, "main", "fast"),
        "forward_main_vs_fast_off": ratio_summary(hosts, "main", "fast_off"),
        "forward_main_vs_nomask_lastlayer": ratio_summary(hosts, "main", "fast_nomask_lastlayer"),
        "forward_main_vs_plus_kernel": ratio_summary(hosts, "main", "fast_plus_kernel"),
        "forward_main_vs_plus_graphs": ratio_summary(hosts, "main", "fast_plus_graphs"),
        "forward_main_vs_main_again": ratio_summary(hosts, "main", "main_again"),
    }
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["forward_main_vs_fast"], indent=1))


if __name__ == "__main__":
    main()
