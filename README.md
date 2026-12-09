# router-bench

A measured study of where Gradiated's `router-1` spends its time, and four changes that keep its
features the same while cutting the forward 3.5x on B300 and 2.6x on H100 for one 1,024-token
request, measured the way Gradiated runs it. Results: `RESULTS.md`.

The changes, ported into their code, are on a fork:
[wthrajat/gradiated](https://github.com/wthrajat/gradiated), branch `router-1-faster` (four
changes plus the queue fix; `ROUTER_FAST_FORWARD=off` keeps the stock forward) and branch
`batcher-tie-break` (the queue fix alone).

`router-1` is Qwen3.5-2B cut after layer 12 plus a small head per router (a customer can have several routers). It runs in front of
every routed request. The runtime is in
[Gradiated/gradiated](https://github.com/Gradiated/gradiated) under
`product/inference/runtimes/router`. That repository has no license, so this one contains only
our own harness: it reads their code from a local checkout at a pinned commit and never
redistributes it.

## What is here

| Path | What it is |
|---|---|
| `NOTEBOOK.md` | Dated lab notebook: every decision, run, result and dead end |
| `predictions/` | Predictions written (and hashed in the notebook) before each measurement |
| `results/` | Raw results per run, with GPU, driver and software versions |
| `harness/variants.py` | The variants, swapped into their runtime by `ROUTER_VARIANT` |
| `harness/gdn_conv.py` | The CUDA kernel (NVRTC-compiled, launched with the CUDA driver API) |
| `harness/modal_app.py` | Every Modal run, one container per phase, with hard deadlines |
| `harness/profile_forward.py` | Per-variant latency, energy (NVML) and kernel profile |
| `harness/test_gdn_conv.py` | Kernel exactness and timing |
| `harness/turn_cache_probe.py` | What a per-session cache across agent turns would save |
| `harness/http_sweep.py` | Round 2: closed-loop HTTP load at rising concurrency, one server per arm, raw asyncio client |
| `harness/stage_times.py` | Round 2: per-request timestamps for each serving stage (`ROUTER_STAGE_TIMES`) |
| `harness/frontend_profile.py` | Round 2: CPU profile of the web front end (`ROUTER_PROFILE`) |
| `harness/tokenize_cost.py` | Round 2: cost of the training-only part of prompt tokenizing |
| `harness/fair_queue.py` | Round 2: other queueing rules for their batcher (`ROUTER_SCHEDULER`: `age_tie`, `sfq`) |
| `harness/scheduler_sim.py` | Round 2: virtual-clock simulation of the batcher, calibrated from the B300 records |
| `harness/summarize_sweeps.py` | Round 2: tables from the sweep results |
| `harness/live_check.py` | Live check: their image, bundle build, entrypoint settings, 8 CPUs / 48 GiB, their scripts, no wrapper |
| `harness/live_bundle.py` | Live check: lays out each version's bundle from its own Dockerfile and runs its build checks |
| `harness/live_load.py` | Live check: load with http_bench.py's own client in 4 processes, server pinned to 8 CPUs |
| `harness/live_tiebreak.py` | Live check: the tie-break pattern with http_bench.py's own client in one process |
| `harness/summarize_live.py` | Live check: per-host and across-host summaries (`results/live/`) |

## The variants (`ROUTER_VARIANT` in the harness, `ROUTER_FAST_FORWARD` on the fork)

- `nomask`: run right-padded batches without the padding mask. Padding sits after each
  sequence's last token, and every layer is causal, so real tokens never see it.
- `lastlayer`: the last layer (full attention) computes keys and values for all tokens, but the
  query, attention, gate, output projection and MLP only at the last real token.
- `fusedconv`: one CUDA kernel replaces the Gated DeltaNet short-conv sequence (transpose copy,
  depthwise conv, SiLU, transpose, three reshape copies). Bit-identical to PyTorch's path.
- `graphs`: one CUDA graph per (rows, width) class, captured at startup; eager above 8,192
  padded tokens.

## Reproduce

```sh
git clone https://github.com/Gradiated/gradiated third_party/gradiated
git -C third_party/gradiated checkout 05b1b6e1c935bfc7be14d6d1061ca30c12ad2128
python3 harness/layout.py third_party/gradiated build/runtime

uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch==2.15.0 \
  transformers==5.23.0 tokenizers==0.23.3 safetensors==0.8.0 huggingface-hub==2.4.0 numpy==2.5.4 \
  uvicorn==0.38.0 einops==0.8.2 pytest httpx fastapi
.venv/bin/python harness/cpu_exactness.py build/runtime/product/inference/runtimes/router HF_CACHE out.json

modal run harness/modal_app.py::download
modal run --detach harness/modal_app.py::main --phase smoke2      # L4, short
modal run --detach harness/modal_app.py::main --phase phase4      # H100

# Live check (their image and bundle, no wrapper): build/live/<version> is a git archive of
# product/inference for main, batcher-tie-break and router-1-faster
modal run harness/live_check.py::main --gpu l4 --count 1 --plan dry
modal run --detach harness/live_check.py::main --gpu b300 --count 3 --plan full
modal run --detach harness/live_check.py::main --gpu load_b300 --count 3 --plan load
modal run harness/live_check.py::fetch --run-ids RUN_ID[,RUN_ID...]

# Round 2: HTTP sweeps and queueing rules
modal run --detach harness/modal_app.py::main --phase sweep_l4                   # dry run, L4
modal run --detach harness/modal_app.py::repeat --gpu b300 --count 2 --kind sweep
modal run --detach harness/modal_app.py::main --phase sched_b300
.venv/bin/python harness/scheduler_sim.py build/runtime/product/inference/runtimes/router \
  results/scheduler_sim.json results/20261208T191748Z-sweep_b300-r0 results/20261208T191748Z-sweep_b300-r1   # free, CPU
```
