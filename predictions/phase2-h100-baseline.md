# Predictions for Phase 2 (H100, bf16), written before the run

Written: 2026-12-08, before any GPU measurement of router-1 by us. The sha256 of this
file is recorded in NOTEBOOK.md. Ranges are 80% intervals unless noted.

## Model
Forward time ≈ fixed cost + compute.
- Fixed cost: launching ~400-700 small GPU tasks from Python (HF eager modules plus fla's
  multi-kernel Triton path for 9 Gated DeltaNet layers). Mostly CPU time; the GPU waits.
- Compute: 1.37 GFLOP per token. Big GEMMs reach ~600 TFLOP/s on an H100; at 1k tokens
  ~400 TFLOP/s. Gated DeltaNet chunk kernels add ~1-2 ms at 1k. Full attention (3 layers)
  grows with the square of the length and, with a padding mask, runs without flash
  kernels on K/V repeated 4x.

## P1. Baseline reproduces their published H100 numbers
| Shape | Theirs | Predicted (ours) |
|---|---|---|
| 1 x 1024 | 16.6 ms | 14-20 ms |
| 1 x 4096 | 23 ms | 20-28 ms |
| 1 x 8192 | 45 ms | 38-52 ms |
Modal's host CPU differs from Nebius; launch-bound shapes may move more than long ones.

## P2. Profile at 1 x 1024 (baseline)
- GPU busy time (union of kernel intervals): 3.5-6 ms per forward.
- GPU idle share: 60-80%.
- Kernels per forward: 350-800.
If GPU idle share is below 30%, the launch-overhead story is wrong (stop rule).

## P3. nomask vs baseline (median latency change)
| Shape | Predicted |
|---|---|
| 1 x 1024 | -3% to -12% |
| 1 x 8192 | -10% to -25% |
| 16 x 4096 (throughput) | +5% to +20% |

## P4. lastlayer vs baseline
| Shape | Predicted |
|---|---|
| 1 x 1024 | 0% to -4% |
| 1 x 8192 | -4% to -9% |
| 16 x 4096 (throughput) | +4% to +9% |

## P5. Both (nomask + lastlayer) vs baseline
| Shape | Predicted |
|---|---|
| 1 x 1024 | -4% to -15% |
| 1 x 8192 | -15% to -30% |
| 16 x 4096 (throughput) | +10% to +28% |

## P6. Energy per forward (baseline)
- 1 x 1024: 2.5-5 J (GPU mostly waiting, ~150-300 W average).
- 16 x 4096: average power 450-700 W.

## P7. HTTP bench (their script), baseline
- 1.2k prompts, concurrency 1: p50 20-30 ms (theirs 24 ms).
- 1.2k prompts, concurrency 32: 85-115 req/s (theirs 101).
- With both variants: c=1 p50 1-4 ms lower; c=32 throughput +3% to +15%.

## P8. Decision
I expect (70%) the two exact variants to give less than 15% at 1k tokens, so the stop rule's
first half fires for them alone, while the long-prompt gain passes 20% (55%). If P2 holds, the
next lever is launch overhead: CUDA graphs and FlashQLA (Phase 3).
