"""Where the backbone forward spends its time, per variant, on one GPU.

For each shape (rows x prompt tokens) and variant:
- first-call time (includes compile/autotune of a new shape),
- steady latency over interleaved rounds (variants alternate, so drift hits all equally),
- energy per forward from NVML's cumulative counter,
- for trace shapes: kernels per forward, GPU busy time (union of kernel intervals,
  so overlap is never double counted) and the top kernels.

    python profile_forward.py RUNTIME OUT_DIR [VARIANTS] [SHAPES] [TRACE_SHAPES] [ROUNDS]
    VARIANTS e.g. baseline,nomask,lastlayer,nomask+lastlayer
    SHAPES   e.g. 1x128,1x1024,1x4096,1x8192,8x1024,16x4096
"""

import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

RUNTIME = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
VARIANTS = (sys.argv[3] if len(sys.argv) > 3 else "baseline,nomask,lastlayer,nomask+lastlayer").split(",")
SHAPES = (sys.argv[4] if len(sys.argv) > 4 else "1x128,1x1024,1x4096,1x8192,8x1024,16x4096").split(",")
TRACE_SHAPES = set((sys.argv[5] if len(sys.argv) > 5 else "1x1024,1x4096").split(","))
ROUNDS = int(sys.argv[6]) if len(sys.argv) > 6 else 20
ENERGY_SECONDS = 5.0

sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location("service", RUNTIME / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service"] = service
spec.loader.exec_module(service)

import torch  # noqa: E402
import nvml_energy  # noqa: E402
import variants  # noqa: E402


def load_forwards():
    pinned = json.loads((RUNTIME / "backbone.json").read_text())
    _, _, baseline = service.load_backbone(pinned["repository"], pinned["revision"], pinned["layer"],
                                           "cuda", "bfloat16", str(Path.home() / "hf"))
    if getattr(baseline, "variant", "baseline") != "baseline":
        raise SystemExit("run with ROUTER_VARIANT unset: variants are built from the baseline model here")
    captured = variants.closure_values(baseline)
    forwards = {}
    for name in VARIANTS:
        flags = variants.parse_flags(name.replace("+", ","))
        forwards[name] = baseline if not flags else variants.make_forward(
            captured["lm"], captured["pad_id"], captured["device"], flags)
    return forwards


def inputs(shape, salt=0):
    """Rows of mixed lengths up to `length`, right-padded like real traffic.

    A shape whose length is a multiple of 64 with one row has no padding: that is the
    unpadded control, where Transformers drops the mask by itself.
    """
    rows, length = (int(part) for part in shape.split("x"))
    lengths = [length - (i * 37) % max(1, length // 8) for i in range(rows)]
    sequences = [[1000 + (i * 7 + j * (1 + salt) + salt * 13) % 5000 for j in range(n)]
                 for i, n in enumerate(lengths)]
    return sequences, service.padded_width(max(lengths))


def timed(forward, sequences, width):
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = forward(sequences, width)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000, result


def energy_per_call(forward, sequences, width):
    """Energy per forward. The window starts and ends on a counter update, so the
    counter's step size does not bias either end."""
    try:
        torch.cuda.synchronize()
        previous = nvml_energy.energy_mj()
        while nvml_energy.energy_mj() == previous:  # align the start to a counter update
            forward(sequences, width)
            torch.cuda.synchronize()
        first, started, calls = nvml_energy.energy_mj(), time.perf_counter(), 0
        while calls < 10 or time.perf_counter() - started < ENERGY_SECONDS:
            forward(sequences, width)
            calls += 1
        torch.cuda.synchronize()
        last = nvml_energy.energy_mj()
        while nvml_energy.energy_mj() == last:  # align the end; the extra calls are counted
            forward(sequences, width)
            calls += 1
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        joules = (nvml_energy.energy_mj() - first) / 1000
        return {"joules_per_call": joules / calls, "avg_power_w": joules / elapsed, "calls": calls,
                "seconds": elapsed, "source": "nvml_energy_counter"}
    except (nvml_energy.NvmlError, OSError) as error:
        return sampled_energy(forward, sequences, width, str(error))


def sampled_energy(forward, sequences, width, reason):
    try:
        calls = 0
        with nvml_energy.PowerSampler() as sampler:
            started = time.perf_counter()
            while calls < 10 or time.perf_counter() - started < ENERGY_SECONDS:
                forward(sequences, width)
                calls += 1
            torch.cuda.synchronize()
        joules = sampler.joules()
        return {"joules_per_call": joules / calls, "calls": calls, "source": "sampled_power",
                "counter_error": reason}
    except (nvml_energy.NvmlError, OSError) as error:
        return {"error": f"{reason}; sampling failed: {error}"}


def union_us(intervals):
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def trace(forward, sequences, width, label, iterations=5):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iterations):
            forward(sequences, width)
        torch.cuda.synchronize()
    kernels = [event for event in prof.events() if event.device_type.name == "CUDA"]
    if not kernels:
        return {"error": "the profiler saw no CUDA kernel events"}
    intervals = [(k.time_range.start, k.time_range.end) for k in kernels]
    launches = [e for e in prof.events() if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC",
                                                         "cuLaunchKernelEx")]
    by_name = {}
    for kernel in kernels:
        entry = by_name.setdefault(kernel.name, [0, 0.0])
        entry[0] += 1
        entry[1] += kernel.time_range.end - kernel.time_range.start
    top = sorted(by_name.items(), key=lambda item: -item[1][1])[:15]
    prof.export_chrome_trace(str(OUT / f"trace-{label}.json"))
    return {
        "kernels_per_forward": len(kernels) / iterations,
        "launch_calls_per_forward": len(launches) / iterations,
        "gpu_busy_ms_per_forward": union_us(intervals) / iterations / 1000,
        "top_kernels": [{"name": name[:120], "count_per_forward": count / iterations,
                         "ms_per_forward": total / iterations / 1000} for name, (count, total) in top],
    }


def launch_probe(iterations=3000):
    """Host cost of one tiny kernel launch on this machine (no GPU work to speak of)."""
    tiny = torch.zeros(1, device="cuda")
    for _ in range(100):
        tiny.add_(1)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        tiny.add_(1)
    torch.cuda.synchronize()
    return {"us_per_launch_torch_add": (time.perf_counter() - started) / iterations * 1e6}


def relative_l2(got, want):
    got, want = got.double(), want.double()
    return ((got - want).norm(dim=1) / want.norm(dim=1)).max().item()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    forwards = load_forwards()
    report = {"variants": VARIANTS, "rounds": ROUNDS, "launch_probe": launch_probe(), "shapes": {}}
    for shape in SHAPES:
        sequences, width = inputs(shape)
        entry = {"width": width, "variants": {}}
        reference = None
        for name, forward in forwards.items():
            first_ms, result = timed(forward, sequences, width)
            for _ in range(2):
                timed(forward, sequences, width)
            if reference is None:
                reference = result
            # first_call_ms: only the first variant pays this shape's autotune
            entry["variants"][name] = {"first_call_ms": first_ms,
                                       "rel_l2_vs_first_variant": relative_l2(result, reference)}
        fresh, fresh_width = inputs(shape, salt=1)
        fresh_reference = forwards[VARIANTS[0]](fresh, fresh_width)
        for name, forward in forwards.items():
            entry["variants"][name]["rel_l2_fresh_input_vs_first_variant"] = relative_l2(
                forward(fresh, fresh_width), fresh_reference)
        samples = {name: [] for name in forwards}
        names = list(forwards)
        for round_index in range(ROUNDS):
            offset = round_index % len(names)  # rotate the order so no variant always goes first
            for name in names[offset:] + names[:offset]:
                samples[name].append(timed(forwards[name], sequences, width)[0])
        for name, forward in forwards.items():
            values = sorted(samples[name])
            stats = entry["variants"][name]
            stats.update({"median_ms": statistics.median(values), "p10_ms": values[len(values) // 10],
                          "p90_ms": values[(len(values) * 9) // 10], "min_ms": values[0]})
        for name, forward in forwards.items():
            entry["variants"][name]["energy"] = energy_per_call(forward, sequences, width)
        if shape in TRACE_SHAPES:
            for name, forward in forwards.items():
                stats = entry["variants"][name]
                stats["trace"] = trace(forward, sequences, width, f"{shape}-{name}")
                if "error" not in stats["trace"]:
                    busy = stats["trace"]["gpu_busy_ms_per_forward"]
                    stats["gpu_idle_share"] = max(0.0, 1 - busy / stats["median_ms"])
        report["shapes"][shape] = entry
        (OUT / "profile.json").write_text(json.dumps(report, indent=1))
        print(json.dumps({shape: {n: round(v["median_ms"], 2) for n, v in entry["variants"].items()}}), flush=True)


if __name__ == "__main__":
    main()
