# Predictions for Phase 4 (H100, fused conv kernel + full combination) and B300, before the runs

Written 2026-12-08 before any H100 or B300 run of the fused kernel. 80% intervals.
"full" = nomask + lastlayer + fusedconv + graphs (graphs only up to 8,192 padded tokens).

## H100 forward medians
| Shape | baseline (measured P2) | nomask+lastlayer+graphs (measured) | full (predicted) |
|---|---|---|---|
| 1x120 | 22.8 ms | 2.61 | 2.3-2.7 |
| 1x1000 | 24.5 | 5.87 | 5.0-5.7 |
| 1x4000 | 28.4 | 20.6 | 14-17 |
| 1x8000 | 52.5 | 41.4 | 30-35 |
| 8x1000 | 50.1 | 44.2 | 31-37 |
| 16x4000 (eager) | 392.6 | 345.6 (no graphs) | 250-280 |

## H100 kernel alone (16x4000, real weights)
Transformers path 7-12 ms; fused kernel 0.5-0.9 ms (55-75% of 3.35 TB/s).

## B300 (production GPU)
- Baseline 1x120 (launch-bound): within +-30% of the H100's 22.8 ms (host-bound, not GPU-bound).
- Baseline 16x4000: 1.6-2.4x faster than the H100 (175-245 ms).
- Full 1x1000: 2.5-4.5 ms.
- Their claim "a B300 is at least as fast" holds, but for short prompts the B300's extra speed is
  mostly wasted without graphs (baseline 1x120 B300/H100 ratio > 0.7).
