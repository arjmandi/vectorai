# Why we withdrew the first CPU comparison

**The original low-precision CPU run could not reliably distinguish adjacent positions.** With a fixed input repeated over 256 positions starting at 7,132, the rotated vectors were exactly the same in 247 of 255 adjacent pairs. The GPU and both float32 tests distinguished all 255 pairs. We [reran all 25 methods](ORBIT.md) on the device used to answer questions. Use those results for the intended first-layer study.

[Correction plan](../ORBIT-DEVICE.md) · [Position sweep](../results/orbit_angles.csv) · [First-layer comparison](../results/orbit_devices.csv) · [Code](../experiments/orbit_angles.py) · [Reproduce](../REPRODUCE.md#fq-check-the-rotary-implementation-on-the-serving-device)

## How we caught it

Two studies using the same transported probes and the same value fit gave very different results. Even the norms of the uncompressed attention outputs differed. For the first training question we isolated the operation that moves each query and key to its position. We took identical, already rounded GPU inputs for both devices. The reference rotates them at their integer positions using double-precision sine and cosine, without rounding the output to the model's precision.

| Starting at 7,132 | CPU bfloat16 | CPU float32 | GPU bfloat16 | GPU float32 |
|---|---:|---:|---:|---:|
| Real queries, 118 positions | 82.169% | 0.0074% | 0.159% | 0.0199% |
| Real keys, 118 positions | 7.630% | 0.0008% | 0.072% | 0.0022% |
| Same random vector 256 times | 68.968% | 0.0045% | 0.150% | 0.0120% |

Entries are relative vector errors. An initial spot check used a reference rounded back to bfloat16 and gave 0.052% on the GPU. The unrounded comparison above holds both inputs and reference arithmetic fixed. Across the tested starts through 16,384, the GPU error stayed below 0.24%. The [sweep](../results/orbit_angles.csv) includes much larger starts as numerical diagnostics only. It cannot establish usable model context length.

## Why this matters

In bfloat16 the spacing between representable numbers near 7,132 is 32. In [MLX 0.27.1's fallback code](https://github.com/ml-explore/mlx/blob/v0.27.1/mlx/fast.cpp#L365-L389) the input type is used in constructing the positions and frequencies. The [Metal kernel](https://github.com/ml-explore/mlx/blob/v0.27.1/mlx/backend/metal/kernels/rope.metal#L8-L32) uses floating-point coordinates and angles even for lower-precision inputs. Both positional rounding and frequency precision matter. These are findings for this installed version, device and configuration. Comparing two entire model runs also includes differences in projections and other arithmetic.

A code search of the experiments that explicitly select CPU found the original first-layer study and a separate tiny synthetic Qwen test. The latter uses random weights to exercise the interface. The full story reader [selects the GPU](../src/folio_run.py). The passage encoders in the earlier timing comparisons use a different architecture. We found no evidence from this audit of the same low-precision CPU operation on real question positions in another published comparison in this study.

The two GPU implementations of the shared response control now report relative errors of 0.080365493 and 0.080365502. The new evaluation computes differences between value vectors before adding them to a common answer. The older code computes each answer directly. We also checked agreement separately on every story and key-value head. The [original run](../results/orbit_first.csv) stays available for inspection.
