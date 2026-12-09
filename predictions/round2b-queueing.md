# Predictions: round 2b, queueing rules on a B300

Written 2026-12-08 (UTC) after the calibrated virtual-clock simulation
(`results/scheduler_sim.json`) and before the GPU run.

## Setup being predicted
One B300 container, three servers side by side, all with their unchanged forward ("baseline"):
their Batcher ("theirs"), `age_tie` (ties go to the longest-waiting tenant), and `sfq`
(start-time fair queueing, `fair_queue.py`). Raw closed-loop client, 15 s per point after a 2 s
ramp, 2 passes. Random mode: 16 tenants, 1.2k-token prompts at c=12, 16, 24, and 4.9k at c=16.
Pinned mode: client i always sends for tenant i (ids in their bench's order), at 16 and 24.

## Pinned (each tenant keeps one request in flight)
- P1: theirs, 16 tenants: at least 4 tenants get no answer in a whole point, with 503s > 0, and
  the tenants without answers are the highest ids.
- P2: theirs, 24 tenants: at least 10 tenants get no answer in a whole point.
- P3: age_tie and sfq, 16 and 24 tenants: every tenant answered, 0 errors, answers per tenant
  within 20% of each other.
- P4: age_tie and sfq p99: 150-230 ms at 16 tenants, 200-320 ms at 24.

## Random tenants
- P5: age_tie p99 within 15% of theirs at c=12, 16, 24.
- P6: sfq p99 is 15-30% below theirs at c=16 (1.2k), and its p50 15-45% above.
- P7: throughput of the three rules within 3% of each other at every random point.
- P8: at 4.9k c=16, sfq has fewer 503s than theirs and at least 3x its p50.
