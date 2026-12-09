# Predictions: round 2, HTTP tail latency and the CPU front end

Written 2026-12-09 before any code for this round and before any measurement.

## Setup being predicted
- Our own closed-loop client (`harness/http_sweep.py`) against their unchanged service, run
  through our wrapper. It uses their bench's 64 routers (16 tenants x 4 versions) and the bench's
  prompts (1,150 words, about 1.2k tokens; 4,600 words, about 4.9k tokens).
- All 64 heads are loaded before measuring. Each point runs for a fixed time, and the arms are
  repeated in two passes.
- Three servers in one container on one GPU: baseline, full (nomask+lastlayer+fusedconv+graphs),
  and stub. The stub is the same server with a backbone forward that returns zeros at once,
  which gives the front end's ceiling.
- 1k prompts at concurrency 1, 4, 8, 12, 16, 24, 32 and 64; 4k prompts at 1 and 16.
- Latency is client-side over loopback. The server stamps each stage's start and end with the
  same clock.

## Local, Mac (M4 Pro), stub server on CPU
- L1: render + tokenize (`prompt_ids`) for one 1.2k-token prompt takes 1-4 ms on one thread.
- L2: the stub server peaks at 150-400 req/s at 1k.
- L3: neither HTTP/asyncio nor render+tokenize takes more than 60% of server CPU on its own.
  Low confidence.

## Modal, H100 and B300
- M1: the stub arm peaks at 40-80 req/s at 1k (the front end's ceiling on this host).
- M2: at 1k with c >= 32, full is within 20% of stub, and baseline is within 25% of full.
  Both are front-end bound.
- M3: with warmed heads and hundreds of samples per point, full's p99 at 1k c=8 is at or below
  baseline's. The earlier regression (457 vs 281 ms, 64 requests) does not reproduce. 75%.
- M4: the largest concurrency with client p99 <= 300 ms at 1k is 4-12 for baseline and 8-16 for
  full. The stub arm is at most 1.5x full's. So on this host the GPU changes raise the "active
  requests" limit by at most about 1.5x, because the front end sets it.
- M5: the server process uses 15-35 ms of CPU per 1k request at c=16, for each arm.
- M6: the full arm captures no CUDA graphs while serving (all classes are captured at warmup).
- M7: at c=1, 1k, the server-side stages (queue + GPU pass) are under half of full's client
  latency, and over half of baseline's.
