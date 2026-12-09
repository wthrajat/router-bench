"""The queue tie-break pattern, driven by the router's own bench code.

    python live_tiebreak.py HTTP_BENCH RUNTIME OUT [PASSES]

HTTP_BENCH is that version's bench/http_bench.py. Everything comes from it unchanged: the 64
synthetic router versions in 16 workspaces (make_bundles), the ~1.2k-token prompts (1150 words,
its "1k" setting), the request loop (run), the port, and how it starts and health-checks
service.py. The only new thing is the traffic: all 16 workspaces at once, each keeping exactly
one request in flight (run with concurrency 1 and that workspace's routers), for 15 s per pass.
"""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

BENCH, RUNTIME, OUT = (Path(arg) for arg in sys.argv[1:4])
PASSES = int(sys.argv[4]) if len(sys.argv) > 4 else 2
SECONDS = 15

sys.argv = [str(BENCH), str(RUNTIME), str(OUT)]  # http_bench reads RUNTIME and OUT at import
spec = importlib.util.spec_from_file_location("http_bench", BENCH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
import httpx  # noqa: E402  (the bench client's own dependency)


async def one_pass(client, routers, workspaces, rng):
    stop = asyncio.Event()
    tasks = {
        workspace: asyncio.create_task(bench.run(client, routers, 1150, 1, 0, rng, stop=stop,
                                                 tenant_filter=[r for r in routers if r[0] == workspace]))
        for workspace in workspaces
    }
    await asyncio.sleep(SECONDS)
    stop.set()
    results = {workspace: await task for workspace, task in tasks.items()}
    return [{"workspace": index, "answered": results[w]["requests"], "errors": results[w]["errors"],
             "p50_ms": results[w]["p50_ms"]} for index, w in enumerate(workspaces)]


async def main_async(routers):
    rng = random.Random(0)
    workspaces = sorted({workspace for workspace, _, _ in routers})  # the bench's workspace ids, in id order
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    passes = []
    async with httpx.AsyncClient(limits=limits) as client:
        await bench.run(client, routers, 1150, 8, 32, rng)  # warm heads and shapes, as the bench does
        for number in range(PASSES):
            rows = await one_pass(client, routers, workspaces, rng)
            passes.append(rows)
            print(json.dumps({"pass": number, "answered": [row["answered"] for row in rows],
                              "errors": [row["errors"] for row in rows]}), flush=True)
    return passes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = OUT / "bundles"
    routers = bench.make_bundles(bundles)
    env = dict(os.environ, HF_HOME=str(Path.home() / "hf"))
    log = open(OUT / "service.log", "w")
    process = subprocess.Popen([sys.executable, str(RUNTIME / "service.py"), "--port", str(bench.PORT),
                                "--backbone-file", str(RUNTIME / "backbone.json"), "--local-bundles", str(bundles)],
                               env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        started = time.time()
        while True:
            try:
                if httpx.get(f"http://127.0.0.1:{bench.PORT}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if process.poll() is not None or time.time() - started > 900:
                raise SystemExit("service did not start; see service.log")
            time.sleep(2)
        print(f"ready in {time.time() - started:.0f}s", flush=True)
        passes = asyncio.run(main_async(routers))
        (OUT / "results.json").write_text(json.dumps({"seconds_per_pass": SECONDS, "passes": passes}, indent=1))
    finally:
        process.terminate()
        process.wait(30)


if __name__ == "__main__":
    main()
