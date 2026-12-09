"""GPU check of the fused conv kernel: bit-exact against Transformers' path, and faster.

    python test_gdn_conv.py RUNTIME OUT_JSON

1. Kernel level, random inputs at many shapes (incl. T < 4 and batches): torch.equal with the
   reference sequence, plus max abs difference.
2. Kernel level, the real layer-0 conv weights: timing (CUDA events, median of 50) of the
   kernel, the reference sequence, and fla's own causal conv (if it imports) for comparison.
3. Model level: nomask vs nomask+fusedconv features on padded and unpadded shapes: torch.equal.
"""
import importlib.util
import json
from pathlib import Path
import statistics
import sys

RUNTIME = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
sys.path.insert(0, str(RUNTIME))
spec = importlib.util.spec_from_file_location("service", RUNTIME / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service"] = service
spec.loader.exec_module(service)

import torch  # noqa: E402
import gdn_conv  # noqa: E402
import variants  # noqa: E402

KEY, VALUE = 2048, 2048
report = {"device": torch.cuda.get_device_name(), "kernel_exact": [], "timing": [], "model_exact": []}


def cuda_ms(fn, repeats=50):
    for _ in range(5):
        fn()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


generator = torch.Generator(device="cuda").manual_seed(0)
weight = (torch.randn((KEY * 2 + VALUE, 1, 4), generator=generator, device="cuda") * 0.5).bfloat16()
for batch, length in ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 63), (1, 64), (1, 1000), (2, 1024), (4, 333),
                      (16, 4000)):
    x = (torch.randn((batch, length, KEY * 2 + VALUE), generator=generator, device="cuda") * 2).bfloat16()
    want = gdn_conv.reference_conv_silu_split(x, weight, KEY, VALUE)
    for kernel in gdn_conv.KERNELS:
        got = gdn_conv.conv_silu_split(x, weight, KEY, VALUE, kernel=kernel)
        equal = all(torch.equal(g, w) for g, w in zip(got, want))
        max_abs = max((g.float() - w.float()).abs().max().item() for g, w in zip(got, want))
        mismatched = sum(int((g != w).sum()) for g, w in zip(got, want))
        report["kernel_exact"].append({"kernel": kernel, "shape": [batch, length], "equal": equal,
                                       "max_abs": max_abs, "mismatched_elements": mismatched})
    print(json.dumps(report["kernel_exact"][-1]), flush=True)

# Exhaustive SiLU check: with weights [0, 0, 0, 1] and one token per sequence, the conv output is
# exactly the input value, so the kernel applies SiLU to whatever bf16 value we place there.
# Placing all 65,536 bf16 bit patterns covers every input SiLU can ever see.
patterns = torch.arange(65536, dtype=torch.int32).to(torch.int16)
rows = -(-65536 // (KEY * 2 + VALUE))
flat = torch.zeros(rows * (KEY * 2 + VALUE), dtype=torch.int16)
flat[:65536] = patterns
every_bf16 = flat.view(torch.bfloat16).reshape(rows, 1, KEY * 2 + VALUE).cuda()
identity = torch.zeros((KEY * 2 + VALUE, 1, 4), dtype=torch.bfloat16, device="cuda")
identity[:, :, 3] = 1.0
want = torch.cat([t.reshape(-1) for t in gdn_conv.reference_conv_silu_split(every_bf16, identity, KEY, VALUE)])
report["exhaustive_silu"] = {}
for kernel in gdn_conv.KERNELS:
    got = torch.cat([t.reshape(-1) for t in gdn_conv.conv_silu_split(every_bf16, identity, KEY, VALUE, kernel=kernel)])
    differs = (got.view(torch.int16) != want.view(torch.int16))
    # outputs are laid out q|k|v per row; map each output back to its input value
    inputs = torch.cat([t.reshape(-1) for t in torch.split(every_bf16, [KEY, KEY, VALUE], dim=-1)])
    bad = inputs[differs].float()
    report["exhaustive_silu"][kernel] = {
        "mismatched_inputs": int(differs.sum()),
        "smallest_bad_input": bad.min().item() if bad.numel() else None,
        "largest_bad_input": bad.max().item() if bad.numel() else None,
        "examples": [float(v) for v in bad[:5].tolist()],
    }
print(json.dumps({"exhaustive_silu": report["exhaustive_silu"]}), flush=True)

pinned = json.loads((RUNTIME / "backbone.json").read_text())
_, _, baseline = service.load_backbone(pinned["repository"], pinned["revision"], pinned["layer"], "cuda", "bfloat16",
                                       str(Path.home() / "hf"))
captured = variants.closure_values(baseline)
lm = captured["lm"]
real_weight = lm.layers[0].linear_attn.conv1d.weight.detach()

try:
    from fla.modules.causal_conv1d.ops import causal_conv1d as fla_causal_conv1d
except ImportError:
    fla_causal_conv1d = None
report["fla_conv_available"] = fla_causal_conv1d is not None

for batch, length in ((1, 1000), (1, 4000), (8, 1000), (16, 4000)):
    x = torch.randn((batch, length, KEY * 2 + VALUE), generator=generator, device="cuda").bfloat16()
    row = {"shape": [batch, length],
           "transformers_path_ms": cuda_ms(lambda: gdn_conv.reference_conv_silu_split(x, real_weight, KEY, VALUE))}
    bytes_moved = 2 * x.numel() * 2  # read once + write once, bf16
    for kernel in gdn_conv.KERNELS:
        ms = cuda_ms(lambda: gdn_conv.conv_silu_split(x, real_weight, KEY, VALUE, kernel=kernel))
        row[f"fused_{kernel}_ms"] = ms
        row[f"fused_{kernel}_effective_TBps"] = bytes_moved / (ms / 1000) / 1e12
    if fla_causal_conv1d is not None:
        try:
            w2 = real_weight.squeeze(1)
            row["fla_causal_conv1d_ms"] = cuda_ms(lambda: fla_causal_conv1d(x, weight=w2, activation="silu")[0])
        except Exception as error:  # record, keep going
            row["fla_error"] = f"{type(error).__name__}: {error}"[:200]
    report["timing"].append(row)
    print(json.dumps(row), flush=True)

eager = variants.make_forward(lm, captured["pad_id"], "cuda", frozenset({"nomask"}))
fused = variants.make_forward(lm, captured["pad_id"], "cuda", frozenset({"nomask", "fusedconv"}))
for rows, length in ((1, 120), (1, 1000), (1, 1024), (4, 1000), (16, 4000)):
    lengths = [length - (i * 37) % max(1, length // 8) for i in range(rows)]
    sequences = [[1000 + (i * 7 + j) % 5000 for j in range(n)] for i, n in enumerate(lengths)]
    width = service.padded_width(max(lengths))
    a, b = eager(sequences, width), fused(sequences, width)
    row = {"shape": [rows, length], "equal": bool(torch.equal(a, b)),
           "max_abs": (a - b).abs().max().item()}
    report["model_exact"].append(row)
    print(json.dumps(row), flush=True)

report["registers_per_thread"] = {kernel: gdn_conv.kernel_registers(kernel) for kernel in gdn_conv.KERNELS}
print(json.dumps(report["registers_per_thread"]), flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=1))
