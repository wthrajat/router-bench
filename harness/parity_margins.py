"""How close each variant stays to the trained features: margins, not just pass/fail.

For every variant, with the router's own fixtures (14 prompts, H100 reference features from
grad's encoder, and the recipe's fitted head with the trainer's logits):
- each prompt alone, and all prompts through the runtime's own Batcher (queue timeout passed
  explicitly, so the stock test's 2 s limit is not involved);
- the stock test's metrics: min cosine, max relative L2, random-head logit error;
- the fitted head: logit error vs the trainer, max probability change, and routing decisions
  (best candidate) compared with the trainer and with the baseline variant.

    python parity_margins.py RUNTIME OUT_JSON VARIANTS
"""
import base64
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

RUNTIME = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
VARIANTS = sys.argv[3].split(",")
sys.path.insert(0, str(RUNTIME))
spec = importlib.util.spec_from_file_location("service", RUNTIME / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service"] = service
spec.loader.exec_module(service)

import numpy  # noqa: E402
import torch  # noqa: E402
import variants  # noqa: E402
from test_service import head_parity_bundle  # noqa: E402


def metrics(got, expected, heads, head, want_logits):
    got = torch.stack([row.double().cpu() for row in got])
    cosine = torch.nn.functional.cosine_similarity(got, expected, dim=1)
    relative = ((got - expected).norm(dim=1) / expected.norm(dim=1)).max()
    want, have = expected @ heads.T, got @ heads.T
    spread = ((have - want).abs().max(dim=0).values / want.std(dim=0)).max()
    logits = torch.tensor(head.apply(got.float().cuda(), list(range(len(got)))), dtype=torch.float64)
    head_error = ((logits - want_logits).abs().max(dim=0).values / want_logits.std(dim=0)).max()
    probability = (torch.sigmoid(logits) - torch.sigmoid(want_logits)).abs().max()
    return {"min_cosine": cosine.min().item(), "max_rel_l2": relative.item(),
            "random_head_logit_error": spread.item(), "fitted_head_logit_error": head_error.item(),
            "max_probability_change": probability.item(),
            "decisions": logits.argmax(dim=1).tolist(), "logits": logits}


def main():
    pinned = json.loads((RUNTIME / "backbone.json").read_text())
    backbone, _, baseline = service.load_backbone(pinned["repository"], pinned["revision"], pinned["layer"],
                                                  "cuda", "bfloat16", str(Path.home() / "hf"))
    captured = variants.closure_values(baseline)
    fixture = json.loads((RUNTIME / "fixtures/feature_parity.json").read_text())
    raw = numpy.frombuffer(base64.b64decode(fixture["features_f32le"]), dtype="<f4").reshape(fixture["shape"])
    expected = torch.from_numpy(raw.copy()).double()
    cases = json.loads((RUNTIME / "fixtures/render_parity.json").read_text())["cases"]
    heads = torch.randn(64, expected.shape[1], generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    heads /= heads.norm(dim=1, keepdim=True)
    with tempfile.TemporaryDirectory() as tmp:
        bundle_backbone, _, want_logits = head_parity_bundle(Path(tmp))  # as their parity test does
        head = service.load_head(Path(tmp), bundle_backbone, device="cuda")
    want_logits = want_logits.double()
    trainer_decisions = want_logits.argmax(dim=1).tolist()

    report = {"trainer_decisions": trainer_decisions, "variants": {}}
    baseline_logits = {}
    for name in VARIANTS:
        flags = variants.parse_flags(name.replace("+", ","))
        forward = baseline if not flags else variants.make_forward(
            captured["lm"], captured["pad_id"], captured["device"], flags)
        alone = [forward([case["ids"]], service.padded_width(len(case["ids"])))[0] for case in cases]
        batcher = service.Batcher(forward, max_batch=64, max_batch_tokens=service.MAX_BATCH_TOKENS,
                                  queue_timeout=60.0)
        futures = [batcher.submit(f"tenant-{i % 3}", case["ids"]) for i, case in enumerate(cases)]
        while batcher.queued:
            batcher.run_batch(batcher.take())
        batched = [future.result(0) for future in futures]
        entry = {}
        for mode, rows in (("alone", alone), ("batched", batched)):
            result = metrics(rows, expected, heads, head, want_logits)
            logits = result.pop("logits")
            result["decision_flips_vs_trainer"] = sum(a != b for a, b in zip(result["decisions"], trainer_decisions))
            if name == VARIANTS[0]:
                baseline_logits[mode] = logits
            else:
                result["max_logit_change_vs_first_variant"] = (logits - baseline_logits[mode]).abs().max().item()
                result["decision_flips_vs_first_variant"] = sum(
                    a != b for a, b in zip(result["decisions"], baseline_logits[mode].argmax(dim=1).tolist()))
            entry[mode] = result
        report["variants"][name] = entry
        print(json.dumps({name: {m: {k: v for k, v in r.items() if k != "decisions"} for m, r in entry.items()}}),
              flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
