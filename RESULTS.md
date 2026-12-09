# Results: making router-1 faster without changing its answers

Measured 2026-12-08 and 2026-12-09 on Modal (B300 SXM6, H100 SXM 80 GB, L4), against
Gradiated/gradiated at `05b1b6e1` and their latest main `67e8ce3c` (the router folder is the same
in both). Every run, prediction and correction: `NOTEBOOK.md`. Raw data: `results/`.

The changes live on a fork, ready to check out:
[wthrajat/gradiated](https://github.com/wthrajat/gradiated), branch `router-1-faster` (the four
changes and the queue fix) and branch `batcher-tie-break` (the queue fix alone).

## The one-paragraph version
router-1's backbone spends most of a short request waiting for Python to launch ~870 small GPU
kernels. Four changes that keep the features the same (CUDA graphs, no padding mask, the last
layer at the last token only, and one CUDA kernel for the Gated DeltaNet short convolution) make
one 1,024-token forward **3.5x faster on B300 and 2.6x on H100**, short ones 5.5-6x, and batches
1.42-1.52x. That is measured the way Gradiated runs it: their CUDA base image, their bundle build,
their entrypoint settings, router-1's production allocation of 8 CPUs and 48 GiB, and their own
benchmark scripts, with no wrapper. Under load the server answers **about 1.6x more requests
per second** (B300 ~120 to ~200, H100 ~107 to ~167), and at 16 requests in flight its p99 stays
under the SDK's 300 ms. Separately, the micro-batcher breaks ties by workspace id: workspaces that
each keep one request in flight are shut out once more of them wait than fit in a batch. With the
server under load, 8 of 16 workspaces on an H100 got 1-13 answers in 15 s while the others got
144-186. Breaking ties by waiting time fixes it.

## Measured their way (the live check)
How: `harness/live_check.py` builds three bundles from git with `harness/live_bundle.py`, following
each version's own Dockerfile and running its vendor.py and verify-build.py. `main` is their
main, `tiebreak` is the queue fix alone, and `fast` is the queue fix plus the four changes. Each
host runs all three in one container, alternated, with their entrypoint's exports and a fresh
compile cache per version. Not copied: their host agent and tailscale (off the runtime's path).
Containers run as root on Modal's gVisor hosts, and the bench client shares the container.

### Speed: their forward_bench.py (p50; stock = median of 3 stock runs per host)
| Shape | B300, 3 hosts | H100, 2 hosts |
|---|---|---|
| 1 x 128 | 13.11 -> 2.14 ms, **6.10x** [6.03-7.79] | 13.38 -> 2.41 ms, **5.55x** [5.43-5.67] |
| 1 x 1,024 | 13.09 -> 3.75 ms, **3.49x** [3.39-4.57] | 13.16 -> 4.98 ms, **2.64x** [2.59-2.69] |
| 1 x 4,096 | 14.08 -> 10.35 ms, 1.37x [1.36-1.68] | 23.12 -> 17.53 ms, 1.32x |
| 1 x 8,192 | 26.28 -> 19.97 ms, 1.32x | 44.91 -> 35.04 ms, 1.28x |
| 8 x 1,024 | 28.05 -> 18.45 ms, 1.52x | 48.52 -> 33.41 ms, 1.45x |
| 16 x 4,096 | 215.9 -> 147.9 ms, 1.46x [1.45-1.47] | 371.4 -> 260.3 ms, 1.43x |

Stock runs per host: main first, the fast bundle with `ROUTER_FAST_FORWARD=off` in the middle,
main again last; they agree within 0-7%. Which change does what (B300 medians, ms):

| Shape | stock | no mask + last layer | plus kernel | plus graphs | all four |
|---|---|---|---|---|---|
| 1 x 128 | 13.11 | 12.93 | 12.43 | 2.22 | 2.14 |
| 1 x 1,024 | 13.09 | 13.13 | 12.53 | 4.30 | 3.75 |
| 8 x 1,024 | 28.05 | 26.88 | 19.38 | 26.09 | 18.45 |
| 16 x 4,096 | 215.93 | 206.34 | 148.16 | 206.29 (eager) | 147.94 |

No mask + last layer, against the stock median per host: 1.04-1.05x on long prompts and
batches on both GPUs, nothing measurable on short ones (0.96-1.04x, inside host drift).

### Exactness: their test_gpu_parity.py, unchanged
H100: 4/4 for main and fast on both hosts. B300: the three feature checks pass for both on every
host; the batched check times out at their 2 s queue limit (`Busy`) for both versions on every
capped run, and on one of two uncapped hosts. It is timing-sensitive on B300 in this setup for
their main too, not a feature difference.

Margins measured earlier through the wrapper (the forward code is the same):
| Check | Result |
|---|---|
| vs trainer's H100 reference features, all four changes (H100) | max rel L2 **1.4e-4**, min cosine 1.000000, 0 decision flips on 14 prompts |
| same, fla's causal_conv1d instead of our kernel (control) | rel L2 **0.0200**, probability change up to 0.0057 |
| our conv kernel vs PyTorch's path, all 65,536 bf16 SiLU inputs | **0 mismatches** on H100 and B300 (fast math: 3) |
| our conv kernel, whole model, 5 shapes | bit-identical features (H100, B300, L4) |
| CPU float32: no mask and last layer vs baseline | 0.0 difference |

### Startup and stalls: their shape_check.py
warm(): B300 52-57 s (main) against 75-85 s (fast); H100 48 s against 76-77 s. After warm(),
fast has no slow pass on any host. Main has one on every B300 host: 1 row at width 3648 took
1.36 s, a shape the stock warmup misses compiling during traffic. The same stall shows up under
load as a ~1.5 s request at concurrency 1 (1 in 400) on main and tiebreak, never on fast.

### Under load: http_bench.py's own client, server on 8 pinned CPUs (`harness/live_load.py`)
Their http_bench.py alone could not test this here: one client process tops out near 50-60
requests/s in this container, so the server barely batched (1.0-1.06 requests per batch), and
64 requests per level make "p99" the second-slowest request. So: 4 client processes running
http_bench.py's own `run`, pinned away from the server's 8 CPUs, 2,400-3,200 requests per level,
~1.2k-token prompts, random workspaces. Per host, B300 (3) then H100 (2):

| | main | fast |
|---|---|---|
| concurrency 1, p50 | 27.7-29.4 ms; 23.4-25.5 ms | 14.2-14.6 ms; 14.9 ms |
| concurrency 8, p99 | 104-122 ms; 101-122 ms | 60-64 ms; 51-62 ms |
| concurrency 16, p90 / p99 | 299-306 / 506-549 ms; 349-373 / 649-675 ms | 92-126 / 141-205 ms; 182-186 / 292-294 ms |
| peak requests/s | 117-124; 105-110 | 183-211; 165-168 |

Peak ratio per host: 1.70x, 1.57x, 1.61x (B300); 1.58x, 1.52x (H100). 16 in flight is the cap
in their rollout doc (`docs/ROUTER_ROLLOUT.md:170-179`). The fast B300 peak is close to the four
client processes' ceiling (~200-220 requests/s), so it may read a little low. At 32 in flight
(past the cap) fast still answers more, but two B300 hosts show a 5 s p99.9 that is not explained.

## The queue: who never gets served
`Batcher.take()` orders waiting workspaces by `(tokens served, workspace id)`. A workspace that
starts waiting copies the lowest waiting count, and its count is deleted when its queue empties.
So workspaces that each keep one request in flight never build up a count, all tie, and the
lowest ids win every batch.

- **Unit test on their main** (`67e8ce3c`, CPU, no GPU, in their test_service.py style): 16
  workspaces, 100 batches. Unchanged: workspaces 0-5 served 100 times each, 6-15 never. With the
  fix: 37-38 each. Their CPU suite (README command): 61 passed on main, 62 with the fix and the
  one changed expected order.
- **Live check under load** (16 workspaces, one ~1.2k-token request in flight each, 15 s, two
  passes, http_bench.py's client, server on 8 CPUs):
  - H100 main: workspaces 0-7 got 144-186 answers. 8-15 got 1-13, with 45-56 503s per pass.
    On one pass all eight got exactly one answer.
  - B300 main: 0-7 got 165-228. 8-11 got 2-53. 12-15 got 1-2 on every pass, with 30-50 503s.
  - With the fix alone: every workspace got 87-113, 0 errors. Fix plus faster forward: 126-199
    each, 0 errors.
- The fix has no consistent effect on random-workspace tails in the live check (c=16 p99 from
  11% lower to 19% higher across hosts). An earlier run through the wrapper found one cost: with 4.9k-token prompts at 16
  in flight, the median went from 45 to 66 ms.
- A light workspace next to a flood keeps its share under the per-workspace rule (simulation
  over their own `take()`, `harness/scheduler_sim.py`), so that rule is worth keeping.
- With their own http_bench.py client alone, the pattern does not appear: it cannot fill the queue.
- If the pattern occurs in production, the workspaces hit are those whose UUIDs sort last. Per
  their docs (not tested), the SDK gives up at 300 ms and, unless `strict=True`, quietly returns
  the router's fallback model (`docs/ROUTER_ROLLOUT.md:179`, `:256`, `:300`).

## Corrections to earlier versions of this file
The first round measured through `harness/service_wrapper.py` (their unchanged service.py with
only the forward swapped) in a debian_slim image with the system Python. Their stock forward is
slower there than in their own bundle (B300 1k: 18.2 ms there, 13.1 ms in the live check), while
the fast forward is about the same (3.82 against 3.75 ms). So these earlier headlines were too
high: single request 4.75x (now 3.5x) on B300 and 2.9x (now 2.6x) on H100; batches 1.55-1.58x
(now 1.42-1.52x); under load 1.8x (now about 1.6x). The energy figures (1.3-5.3x less per forward)
came from that setup and were not re-measured. The old tables stay in NOTEBOOK.md.

## What each change does
- **CUDA graphs**: one graph per (rows, padded width) class up to 8,192 padded tokens, captured in
  warm(); larger batches run eager. Removes host launch cost. Startup +23-28 s (live check).
  Allocated memory unchanged; the allocator reserves 6-8 GiB more (earlier measurement).
- **Fused conv kernel** (`gdn_conv.py`): the 9 Gated DeltaNet layers each did transpose-copy, a
  generic depthwise conv, SiLU on a strided view and 3 reshape copies. One CUDA kernel with
  PyTorch's exact arithmetic: 8.1 -> 1.0 ms per layer at 16x4000 (H100). Ties fla's Triton conv
  end to end, but exact.
- **No padding mask**: lets attention use flash kernels with GQA instead of a materialised mask and
  4x repeated K/V. Safe because padding is after the last real token and every layer is causal.
- **Last layer at the last token**: keys and values for every token, the rest for one token.

## Next opportunity: cache each agent session between turns
9 of the 12 layers keep a fixed-size state. Resuming from the previous turn's state (Transformers'
own cache) instead of re-reading the conversation, H100, eager vs eager, earlier setup:
8k context + 300 new tokens 45.0 -> 15.0 ms; 16k + 300: 87.9 -> 16.0 ms; features identical in 5 of
6 cases. Not a serving design yet (session keys, snapshot points, isolation, eviction).

## Limits
Single cloud (Modal), gVisor sandboxes with a hidden CPU model, not Gradiated's hosts. 3 B300 and
2 H100 hosts in the live check. HTTP over loopback with the client in the same container. A
closed-loop client never abandons a request at 300 ms the way the SDK does, which flatters tails
under overload. Prompts are uniform in length. The tie-break pattern is a designed test, not
replayed production traffic.
