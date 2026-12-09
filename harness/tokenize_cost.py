"""What the runtime's prompt_ids spends per request, and what it would without the
training-only work (offset mapping and the trained-token mask) it discards.

For the bench's 1k and 4k prompts: median time of render alone, of the runtime's
prompt_ids (render + grad's tokenize_rendered), and of render + a plain tokenizer call
returning only input_ids. Checks that both give identical ids.

    python tokenize_cost.py RUNTIME BUNDLE_DIR_OR_BUNDLES_ROOT OUT_JSON
"""
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

RUNTIME, BUNDLE, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(RUNTIME))
spec = importlib.util.spec_from_file_location("service", RUNTIME / "service.py")
service = importlib.util.module_from_spec(spec)
sys.modules["service"] = service
spec.loader.exec_module(service)
bench_spec = importlib.util.spec_from_file_location("their_http_bench", RUNTIME / "bench/http_bench.py")


def load_tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    pinned = json.loads((RUNTIME / "backbone.json").read_text())
    cache = os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))  # as the service's main()
    path = snapshot_download(pinned["repository"], revision=pinned["revision"], cache_dir=cache,
                             allow_patterns=["*.json", "*.txt", "*.jinja", "merges.txt"])
    return AutoTokenizer.from_pretrained(path)


def median_ms(function, rounds=200):
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 4)


def main():
    sys.argv = [sys.argv[0], str(RUNTIME), str(OUT.parent)]  # their bench module reads these
    bench = importlib.util.module_from_spec(bench_spec)
    bench_spec.loader.exec_module(bench)
    tokenizer = load_tokenizer()
    bundle = BUNDLE if (BUNDLE / "router_config.json").exists() else sorted(BUNDLE.iterdir())[0]
    cfg = json.loads((bundle / "router_config.json").read_text())
    report = {}
    for label, words in (("1k", 1150), ("4k", 4600)):
        rng = random.Random(0)
        chats = [bench.prompt(rng, words) for _ in range(16)]  # different prompts, cycled per call
        turn = iter(range(10**9))

        def plain(messages):
            ids = tokenizer(service.render(cfg, messages).text, add_special_tokens=False)["input_ids"]
            return ids[-cfg["max_seq_len"]:]

        def next_chat():
            return chats[next(turn) % len(chats)]

        same = all(service.prompt_ids(tokenizer, cfg, chat) == plain(chat) for chat in chats)
        report[label] = {"prompts": len(chats), "tokens": len(plain(chats[0])), "identical_ids": same,
                         "render_ms": median_ms(lambda: service.render(cfg, next_chat())),
                         "prompt_ids_ms": median_ms(lambda: service.prompt_ids(tokenizer, cfg, next_chat())),
                         "render_plus_plain_tokenize_ms": median_ms(lambda: plain(next_chat())),
                         "rendered_chars": len(service.render(cfg, chats[0]).text)}
        print(label, report[label], flush=True)
    OUT.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
