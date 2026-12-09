"""What CUDA graphs cost at startup: warmup time and GPU memory, against the runtime's own warmup.

Runs the runtime's `warm()` twice in one process:
1. baseline forward over its own warmup shapes (what the service does today);
2. the full variant over every graph class (what our wrapper's warmup does), capturing graphs.
Reports seconds and allocated / reserved / peak GPU memory after each.

    python graph_cost.py RUNTIME OUT_JSON
"""
import importlib.util
import json
from pathlib import Path
import sys
import time

RUNTIME = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
sys.path.insert(0, str(RUNTIME))
spec = importlib.util.spec_from_file_location("service", RUNTIME / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service"] = service
spec.loader.exec_module(service)

import torch  # noqa: E402
import variants  # noqa: E402


def memory():
    gib = 2 ** 30
    return {"allocated_gib": torch.cuda.memory_allocated() / gib, "reserved_gib": torch.cuda.memory_reserved() / gib,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / gib}


def main():
    pinned = json.loads((RUNTIME / "backbone.json").read_text())
    backbone, tokenizer, baseline = service.load_backbone(pinned["repository"], pinned["revision"], pinned["layer"],
                                                          "cuda", "bfloat16", str(Path.home() / "hf"))
    captured = variants.closure_values(baseline)
    report = {"after_load": memory()}

    started = time.time()
    service.warm(tokenizer, baseline, backbone, shapes=service.warmup_shapes())
    torch.cuda.synchronize()
    report["baseline_warm"] = {"seconds": time.time() - started, "shapes": len(service.warmup_shapes()), **memory()}

    full = variants.make_forward(captured["lm"], captured["pad_id"], captured["device"],
                                 frozenset({"nomask", "lastlayer", "fusedconv", "graphs"}))
    shapes = variants.graph_warmup_shapes(service)()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    service.warm(tokenizer, full, backbone, shapes=shapes)
    torch.cuda.synchronize()
    report["full_warm_with_graphs"] = {"seconds": time.time() - started, "shapes": len(shapes),
                                       "graphs": full.graph_count(), **memory()}
    print(json.dumps(report), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
