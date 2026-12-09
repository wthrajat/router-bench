# Results: making router-1 faster without changing its answers

Measured 2026-12-08 on Modal (H100 SXM 80 GB, B300 SXM6, L4), Gradiated/gradiated @ `05b1b6e1`,
their hash-pinned stack (torch 2.15.0+cu132, transformers 5.23.0, fla-core 0.6.0, triton 3.9.0).
Full detail, every run and every correction: `NOTEBOOK.md`. Raw data: `results/`.

## The one-paragraph version
router-1's backbone spends most of a short request waiting for Python to launch ~870 small GPU
kernels: on a 1k-token request the GPU sat idle 74% of the time on the H100 host we profiled and 72%
on a B300. On a typical H100 host from the five-host repeat it works out to about 57% (derived: 6.27
ms of GPU work in a 14.59 ms median forward). Four changes that keep the trained features (CUDA
graphs, no padding mask, last layer at the last token only,
and one CUDA kernel for the Gated DeltaNet short convolution) make a single 1k-token request 2.9x
faster on H100 and 4.75x on B300, short ones 6-8x, long batches ~1.55x, and cut energy per
request by 1.3-5x. Features move by at most 1.4e-4 relative L2 against the trainer's reference on
H100, with zero routing-decision flips on their 14 test prompts.

Under load over HTTP (round 2, B300): throughput 114 -> 210 req/s at 1.2k tokens, and at 16
concurrent requests (the cap in their rollout doc, `docs/ROUTER_ROLLOUT.md:170-179`) the share answered within the SDK's
300 ms goes from 89% to 99%. Beyond the forward: the micro-batcher breaks ties by workspace id, so
when more tenants than fit in a batch each keep a request in flight, the ones whose ids sort last
are shut out. On a B300 with 16 such tenants, ids 8-15 got no answer while the load lasted (every
request timed out at 2 s) while ids 0-7 got ~250 each per 15 s. Breaking ties by waiting time fixes it.

## Speed (backbone forward; median across fresh containers, [min-max])
| Shape (rows x tokens) | H100, 5 hosts | B300 (production GPU), 3 hosts |
|---|---|---|
| 1 x 120 | 14.5 -> 2.50 ms, **5.8x** [5.5-6.9] | 17.4 -> 2.23 ms, **7.8x** [4.2-8.1] |
| 1 x 1,000 | 14.6 -> 5.12 ms, **2.9x** [2.7-3.4] | 18.2 -> 3.82 ms, **4.75x** [2.4-4.8] |
| 1 x 4,000 | 25.6 -> 17.6 ms, **1.46x** [1.42-1.49] | 18.2 -> 10.2 ms, **1.78x** [1.45-1.83] |
| 8 x 1,000 | 50.0 -> 33.0 ms, **1.52x** | 29.7 -> 18.7 ms, **1.59x** |
| 16 x 4,000 | 391 -> 252 ms, **1.55x** | 231 -> 146 ms, **1.58x** |
Baseline = their runtime's own forward, unchanged. Full = all four changes. Hosts vary: their own
`forward_bench.py` gives 13-17 ms at 1k on our H100 hosts (README: 16.6 ms) and 8.5-17.8 ms on B300 hosts.

## Energy (GPU energy per forward from NVML's counter, baseline / full)
H100: 3.1x less at 120 tokens, 1.6x at 1k, 1.3x at 4k, 1.47x at 16x4000.
B300: 5.3x less at 120 tokens, 2.4x at 1k, 1.4x at 4k, 1.52x at 16x4000.
(GPU board only; 5 s windows aligned to counter updates.)

## Exactness
| Check | Result |
|---|---|
| Their parity test (stock 2 s timeout), baseline and full, alternating B F B F | 4/4 OK each, H100 and B300 |
| vs trainer's H100 reference features, full combination (H100) | max rel L2 **0.0001**, min cosine 1.000000, 0 decision flips |
| same, fla's causal_conv1d instead of our kernel (control) | rel L2 **0.0200**, prob change up to 0.0057 |
| our conv kernel vs PyTorch's path, all 65,536 bf16 SiLU inputs | **0 mismatches** on H100 and B300 (fast math: 3) |
| our conv kernel, whole model, 5 shapes | bit-identical features (H100, B300, L4) |
| CPU float32: nomask and lastlayer vs baseline | 0.0 difference |
The conv step's fp32 accumulation is tested on random inputs, not proven; SiLU is proven exhaustively.

## What each change does (H100, eager unless noted)
- **CUDA graphs** (the big one for single requests; batches above 8,192 padded tokens run eager):
  removes host launch cost. 1x1000 22.9 -> 5.9 ms on a slow H100 host, on top of nomask+lastlayer
  (untouched baseline there: 23.6 ms). Startup +24 s on that host (194 graphs; on a B300 host our
  startup was faster than theirs, 20.5 vs 43.1 s). Allocated GPU memory unchanged (2.24 GiB); the
  allocator reserves 6-8 GiB more (+6.2 H100, +8.3 B300). At 8x1000 the fused kernel matters more.
- **Fused conv kernel**: 9 Gated DeltaNet layers each did transpose-copy, a generic depthwise conv,
  SiLU on a strided view and 3 reshape copies. One kernel: 8.1 -> 1.0 ms per layer at 16x4000;
  the forward at 16x4000 drops 345 -> 255 ms. Ties fla's Triton conv end to end, but exact.
- **No padding mask**: lets attention use flash kernels with GQA instead of a materialised mask and
  4x repeated K/V: -13% at 8k tokens.
- **Last layer at the last token**: up to -8% on long prompts (-7.5% at 8k, -6.5% at 16x4000).

## End to end over HTTP, under load (round 2)
Their unchanged server through our wrapper; our closed-loop client (`harness/http_sweep.py`);
three servers side by side in each container (their forward, ours, and "no backbone", whose
forward returns zeros at once); 64 router versions over 16 tenants, all heads loaded first;
1.2k-token prompts; 15 s per point, 2 passes. 1 H100 and 2 B300 containers (the two B300s
agree within ~5%). Modal's sandboxed hosts, client in the same container.

| B300 (container r0; r1 agrees within ~5%) | their forward | ours | no backbone |
|---|---|---|---|
| one request alone, p50 | 22.5 ms | 8.4 ms | 3.8 ms |
| throughput once levelled off (mean of 8+ concurrent) | 114 req/s | 210 req/s (1.8x) | ~490 req/s |
| p99 at 16 concurrent | 541 ms | 304 ms | 130 ms |
| requests within the SDK's 300 ms at 16 concurrent (r0 and r1 pooled) | 89.2% | 98.9% | 100% |
| p99 at 8 / 12 / 16 concurrent | 108 / 326 / 541 ms | 61 / 184 / 304 ms | 27 / 76 / 130 ms |
16 concurrent is the cap in their rollout doc (`docs/ROUTER_ROLLOUT.md:170-179`). With p99 <= 300 ms as the bar, their
forward passes at 8 and ours at 12; ours misses at 16 by 4-9 ms (304 and 309 ms on r0 and r1),
and on a third, faster B300 (round 2b) theirs passes at 12 (296 ms). With 170 ms as the bar (300
minus the EU placement's worst 130 ms hop), both pass at 8 and fail at 12.
H100: 26 -> 11 ms alone, 83 -> 141 req/s (1.7x), p99 at 16 799 -> 431 ms, within 300 ms 80.5% -> 93.7%.

- **On Modal, their httpx-based bench measures its own client at high concurrency.** At 32
  concurrent, all three servers gave 33-41 req/s through httpx (as their `http_bench.py` sends
  requests), the no-backbone one included, with the client at 0.95-0.96 of a core; a raw HTTP/1.1
  client drove the same server to ~490. So our earlier Modal HTTP throughput numbers were
  client-limited, and an earlier version of this file was wrong to say "at concurrency 32+ the CPU
  front end is the limit". This is about our Modal runs: their README's numbers look server-bound
  (2% 503s after 2 s queue waits at c=128, and ~101 req/s sits between our raw-client ceilings for
  their forward, 83 on H100 and 114 on B300).
- **Under load both real arms are GPU-bound.** Outside the GPU thread their server spends 3.0-4.0 ms
  of CPU per 1.2k-token request at 16 concurrent (HTTP, render, tokenize). The no-backbone arm's
  ~490 req/s is where the batch thread saturates on heads and syncs (~2 ms per request on this
  host), which leaves 2.3x headroom over our forward on the B300 and 3.3x on the H100.
- **After our changes, ~40% of a lone request is outside the GPU** (3.2-3.8 of 8.3-8.9 ms on the
  B300, ~0.7 ms of it client and loopback). grad's `tokenize_rendered` builds training-only offsets
  and a trained-token mask that serving discards: 14-15% of `prompt_ids` time with identical ids
  without it, about 0.3 ms or 3% of a lone request. Small, but free.
- The p99 regression seen before (1k c=8, 281 -> 457 ms) does not reproduce: with warmed heads and
  hundreds of samples, ours is lower at every level in all three containers (c=8: 108 -> 61 ms on
  the B300). The old number came from 64 requests ("p99" = the second slowest) and cold head loads.

## The queue: who waits, and who never gets served (round 2b)
p99 grows much faster than the median: about 4x the median at 12 concurrent, 6-7x at 16, 9-14x
beyond. The stage stamps show the time is spent in the queue, not on the GPU: the slowest 1% at
16 concurrent were passed over by about 10 batches, while at most 16 requests were in the system
and a batch holds ~6. In round 2b, whose records carry the tenant, all 41 of the slowest 1% at 16
concurrent were queued behind another request from their own tenant. The runtime's Batcher orders
waiting tenants by `(tokens served, workspace id)`; a tenant that starts queueing copies the lowest
waiting count, and a tenant's count is deleted when its queue empties. Two things follow:
- **Ties go to the lowest workspace id.** Tenants that each keep one request in flight all sit at
  the same count, so once more of them wait than fit in a batch, the same low ids win every time.
  On a B300 with their unchanged server, 16 tenants each keeping one 1.2k request in flight:
  **ids 0-7 got 239-262 answers per 15 s; ids 8-15 got none while the load lasted, every request
  timing out after 2 s in the queue (503, 56 per 15 s)**, and were served only once the other
  clients stopped. With 24 tenants, ids 8-23 were shut out the same way (112 503s per 15 s). The
  p99 of answered requests stays 96 ms, so a latency view would not show it; an error view would
  show 2.7% (16 tenants) or 5.3% (24) 503s. If that pattern (more than ~8 tenants each resending
  for over 2 s on a saturated runtime) occurs in production, the tenants hit are whichever have the
  workspace UUIDs that sort last.
- **A tenant's second queued request waits behind every newcomer.** That is the fairness rule
  doing its job (a flood cannot starve a light tenant), and it is where the random-load tail comes from.

Two candidate changes, as subclasses in `harness/fair_queue.py`, measured on a third B300 (about
18% faster than r0/r1: compare columns within this table only):
| | their rule | ties to the longest-waiting tenant (one-line change) | start-time fair queueing |
|---|---|---|---|
| 16 tenants, one in flight each: answers per tenant per 15 s | 239-262 (ids 0-7), none (ids 8-15) | 119-130, 0 errors | 119-125, 0 errors |
| 24 tenants, one in flight each | 230-267 (ids 0-7), none (ids 8-23), 112 503s | 80-85, 0 errors | 83-86, 0 errors |
| random tenants, p99 at 12 / 16 / 24 concurrent | 296 / 445 / 801 ms | 299 / 454 / 936 ms | 228 / 382 / 730 ms |
| random tenants, p50 at 16 concurrent | 70.5 ms | 71.9 ms | 90.9 ms |
| 4.9k prompts at 16: p99, 503s over 2 passes, p50 | 1853 ms, 17, 45 ms | 1797 ms, 12, 66 ms | 1281 ms, 0, 258 ms |
The 24-concurrent p99s are noisy (per-pass values 528-1039 ms). A calibrated simulation over
their own `take()`/`passes()` (`harness/scheduler_sim.py`; on the data it was calibrated from it
reproduces the measured p50 within ~1 ms and p99 within 0-4% up to 16 concurrent, and it predicted
7 starved tenants of 16 where 8 were measured) adds: their flood test keeps the light tenant at the
same latency under all three rules (67 ms), while plain first-come-first-served would give it 2 s,
so the per-tenant rule is worth keeping; and first-come-first-served would cut p99 at 16 concurrent
to 183 ms but raise p50 from 81 to 133 ms, so most of the random-load tail is the price of fairness,
not a bug. The tie-break change fixes the starvation and leaves random-load p99 unchanged at 12-16
concurrent, but raises the 4.9k median by ~47% and was 17% worse at 24 concurrent (noisy). Start-time
fair queueing also trims the random-load tail, at the cost of the median. Either change breaks their
`test_an_idle_tenant_banks_no_credit`, whose expected order a, b, b comes from the id tie-break
("no credit" itself still holds).

## Next opportunity: cache each agent session between turns
9 of the 12 layers keep a fixed-size state. Resuming from the previous turn's state (Transformers'
own cache) instead of re-reading the conversation, H100, eager vs eager:
8k context + 300 new tokens 45.0 -> 15.0 ms; 16k + 300: 87.9 -> 16.0 ms; features identical in 5 of
6 cases (1.1e-2 for a 50-token suffix). ~9.4 MiB fixed + ~6 KiB per token per session. With graphs
the resumed cost should fall to a few ms. Not a serving design yet (session keys, snapshot points,
isolation, eviction).

## Limits
Single cloud (Modal), sandboxed (gVisor) hosts with a hidden CPU model; 5 H100 and 3 B300 hosts
for the forward, 1 H100 and 3 B300 for HTTP. HTTP runs over loopback (no network, no TLS) with
the load client in the same container (it used at most 0.11 of a core); Modal's `cpu=10` is a
reservation rather than production's 8-CPU cap. A closed-loop client never abandons a request at
300 ms the way the SDK does, and it slows its own sending when the server slows, which flatters
tails under overload. Prompts are uniform in length and tenants uniform in traffic; the "one
request in flight per tenant" pattern is a designed test of the tie rule, not replayed production
traffic, and it was shown with their forward on one container (plus the Mac and the simulation).
Energy is GPU-only.
