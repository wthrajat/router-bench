# Addendum: predictions for the CUDA graph variants (H100), written before the run

Written 2026-12-08 after the literature scan, before any H100 run. 80% intervals.

Model: graphs remove host launch cost; what remains is GPU busy time (P2 predicted
3.5-6 ms at 1 x 1024) plus a small replay and copy cost (~0.1-0.3 ms).

| Shape | Baseline (P1) | nomask+graphs | nomask+lastlayer+graphs |
|---|---|---|---|
| 1 x 128 | ~14-16 ms | 1.5-4 ms | 1.5-4 ms |
| 1 x 1024 | 14-20 ms | 4-7 ms | 4-7 ms |
| 1 x 4096 | 20-28 ms | 10-17 ms | 9-16 ms |
| 8 x 1024 | ? | 1.3x-2x faster than nomask alone | |
| 16 x 4096 (throughput) | | +0% to +15% vs nomask alone (compute-bound) | |
| 1 x 8192 | eager fallback above 8,192 padded tokens: same as nomask | | |

Parity: graph variants pass their parity test with the same margins as nomask (feature
differences from replay < 1e-3 relative L2 vs eager nomask on fresh inputs).
Risk: capture fails on a host sync inside Transformers or fla (40%); if so, record it and
fall back to per-layer graphs later.
