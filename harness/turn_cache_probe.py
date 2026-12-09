"""How much an agent turn would cost if the router kept each session's state.

Agents call the router every turn with the whole conversation so far. Qwen3.5's Gated DeltaNet
layers keep a fixed-size state, so resuming from the previous turn's state should cost only
the new tokens. This probe measures it at the model level with Transformers' own cache:

- full: the whole (context + new) sequence from scratch, as the runtime does today;
- resumed: context once with use_cache=True, then only the new tokens from that cache.

It reports the feature difference (exactness), the time for the new tokens alone, and the
size of the cached state. It is a measurement of the opportunity, not a serving design.

    python turn_cache_probe.py RUNTIME OUT_JSON
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import statistics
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


DEVICE = os.environ.get("ROUTER_PROBE_DEVICE", "cuda")
SYNC = torch.cuda.synchronize if DEVICE == "cuda" else (lambda: None)
CASES = ((2048, 300), (8000, 300), (8192, 300), (16000, 300), (8000, 50), (8000, 1000)) if DEVICE == "cuda" \
    else ((256, 40), (300, 40), (128, 1))


def timed(fn, repeats=10):
    values = []
    for _ in range(repeats):
        SYNC()
        started = time.perf_counter()
        fn()
        SYNC()
        values.append((time.perf_counter() - started) * 1000)
    return statistics.median(values)


def cache_bytes(cache):
    """Every tensor held by the cache's layers, including dicts of conv and recurrent states."""
    def tensors(value):
        if torch.is_tensor(value):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from tensors(item)

    return sum(t.numel() * t.element_size() for layer in cache.layers for t in tensors(vars(layer)))


def main():
    pinned = json.loads((RUNTIME / "backbone.json").read_text())
    dtype = "bfloat16" if DEVICE == "cuda" else "float32"
    cache_dir = os.environ.get("ROUTER_PROBE_HF", str(Path.home() / "hf"))
    _, _, baseline = service.load_backbone(pinned["repository"], pinned["revision"], pinned["layer"],
                                           DEVICE, dtype, cache_dir, require_fast_kernels=DEVICE == "cuda")
    lm = variants.closure_values(baseline)["lm"]
    lm.config.use_cache = True
    rows = []
    with torch.inference_mode():
        for context, new in CASES:
            ids = torch.tensor([[1000 + (j * 7) % 5000 for j in range(context + new)]], device=DEVICE)
            prefix, suffix = ids[:, :context], ids[:, context:]

            def full():
                return lm(input_ids=ids, use_cache=False).last_hidden_state[0, -1].float()

            prefill = lm(input_ids=prefix, use_cache=True)
            saved = prefill.past_key_values

            def resumed(cache=None):
                cache = copy.deepcopy(saved) if cache is None else cache
                return lm(input_ids=suffix, past_key_values=cache, use_cache=True).last_hidden_state[0, -1].float()

            want, got = full(), resumed()
            caches = [copy.deepcopy(saved) for _ in range(12)]
            row = {"context": context, "new": new,
                   "rel_l2": ((got - want).norm() / want.norm()).item(),
                   "full_ms": timed(full),
                   "resumed_new_tokens_ms": timed(lambda: resumed(caches.pop())),
                   "cache_mib": cache_bytes(saved) / 2**20}
            rows.append(row)
            print(json.dumps(row), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
