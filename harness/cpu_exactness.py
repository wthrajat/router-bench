"""Check on CPU, in float32, that each variant gives the runtime's own features.

Free to run (no GPU). Uses the runtime's load_backbone with the torch fallback
kernels, then compares every variant with the baseline forward on one
right-padded batch of mixed lengths, and with each prompt run alone.

    python cpu_exactness.py RUNTIME_DIR HF_CACHE OUT_JSON
"""

import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

RUNTIME = Path(sys.argv[1]).resolve()
CACHE = str(Path(sys.argv[2]).resolve())
OUT = Path(sys.argv[3])

sys.path.insert(0, str(RUNTIME))
spec = importlib.util.spec_from_file_location("service", RUNTIME / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service"] = service
spec.loader.exec_module(service)

import torch  # noqa: E402
import variants  # noqa: E402

torch.manual_seed(0)
pinned = json.loads((RUNTIME / "backbone.json").read_text())
started = time.time()
backbone, tokenizer, baseline = service.load_backbone(
    pinned["repository"], pinned["revision"], pinned["layer"], "cpu", "float32", CACHE,
    require_fast_kernels=False)
load_seconds = time.time() - started
captured = variants.closure_values(baseline)
lm, pad_id = captured["lm"], captured["pad_id"]

cases = json.loads((RUNTIME / "fixtures/render_parity.json").read_text())["cases"]
real = [case["ids"] for case in cases if 0 < len(case["ids"]) <= 400][:5]
synthetic_lengths = (1, 63, 64, 65, 129, 300)
synthetic = [[1000 + (i * 7 + j) % 5000 for j in range(n)] for i, n in enumerate(synthetic_lengths)]
sequences = real + synthetic
width = service.padded_width(max(len(seq) for seq in sequences))


def relative_l2(got, want):
    return ((got - want).norm(dim=1) / want.norm(dim=1)).max().item()


reference = baseline(sequences, width)
alone = torch.stack([baseline([seq], service.padded_width(len(seq)))[0] for seq in sequences])
report = {
    "machine": platform.platform(), "torch": torch.__version__, "dtype": "float32",
    "load_seconds": round(load_seconds, 1), "width": width,
    "lengths": [len(seq) for seq in sequences],
    "noise_floor_alone_vs_batched_rel_l2": relative_l2(alone, reference),
    "variants": {},
}
for flags in (("nomask",), ("lastlayer",), ("nomask", "lastlayer")):
    forward = variants.make_forward(lm, pad_id, "cpu", frozenset(flags))
    got = forward(sequences, width)
    report["variants"]["+".join(flags)] = {
        "rel_l2_vs_baseline": relative_l2(got, reference),
        "max_abs_vs_baseline": (got - reference).abs().max().item(),
        "rel_l2_vs_alone": relative_l2(got, alone),
    }
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
