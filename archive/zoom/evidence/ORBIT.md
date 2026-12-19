# Can we anticipate where a future question will look?

**Corrected GPU result, 16 December.** Moving story queries to likely future positions lowered first-layer response error from **24.51% to 8.04%**. The most accurate two-sample method used the words of a repetition at future positions and reached 7.47%. Transforming both queries and keys removed explicit weights with 0.27% additional error, versus 2.92% for a key-only shift with the same values. No answer grade was measured.

[Original design](../ORBIT-FIRST.md) · [Device correction](../ORBIT-DEVICE.md) · [Rotation audit](ANGLES.md) · [Derivation](../THEORY.md#569-the-trajectory-of-a-query-at-a-new-position) · [Measurements](../results/orbit_gpu.csv) · [Pooled errors](../results/orbit_gpu_pool.csv) · [Reproduction](../REPRODUCE.md#fq-check-the-rotary-implementation-on-the-serving-device)

**Why the earlier numbers changed.** The [CPU record](../results/orbit_first_pool.csv) is superseded for the intended rotation. Its 27.90% to 12.70% comparison and 0.67% versus 5.02% transformation costs used a low-precision CPU implementation that could map successive positions to the same angle. We repeated all 25 methods on the inference GPU. Two implementations of the shared control on the GPU agreed within 0.000001 percentage points. The [side-by-side table](../results/orbit_devices.csv) preserves both sets of results.

## 1. Predicting a future position

The writer received four training stories. It used the real embedding, normalization and first-layer projections of the [4-bit Qwen3 model](../../bookfield/data/llm.json). Each compact bank contains 192 interior positions plus 24 intact boundary entries per key-value head. Only after completing the banks did we open the stories' **66 questions**. We used up to twelve positions per question, the four query heads addressing each key-value head and all eight groups. This produced 25,344 output vectors per method. Questions include their choices. No answer label was opened.

The error is the square root of the total squared difference divided by total reference energy. Both the story and the eligible question words participate in the response. The second error column measures the change in output for a small change of rotary position at fixed query content. Lower is better in both.

| How we built the first-layer memory | Output error | Rate error |
|---|---:|---:|
| KeyDiff selection | 24.90% | 29.62% |
| Story probes at their original positions, fitted responses | 24.51% | 29.79% |
| Probes from the repetition, fitted responses | 10.58% | 16.79% |
| Repetition content rotated to likely question positions, fitted responses | 7.62% | 12.75% |
| Repetition content rotated to likely question positions, samples on both sides | **7.47%** | 12.19% |
| Story content at likely question positions, key selection alone | 21.30% | 21.52% |
| Same selection, fitted responses | 8.04% | 12.40% |
| Same selection, responses and derivatives | 8.20% | **11.46%** |
| Same selection, samples half a token on either side | 7.95% | 11.94% |

Rotating the story probes improved the ordinary response fit on all four stories and in all 32 combinations of story and key-value head. Against the repetition fit it won 26 of 32. Sampling either side of the desired position improved output error over the derivative fit in 22 of 32 but raised pooled rate error. These are dependent comparisons. There are four independent source units at most. The change in position can change **both** which keys are retained and which values are fitted. This test does not identify their individual shares of the improvement.

## 2. Carrying log weights without a separate mask

Start from the same weighted fit using transported probes and derivatives. Preserve its value vectors. Replace the additive log weight, keeping the width at 128. For the last three rows use the ordinary projection criterion without an additional derivative penalty. Compare with the [key-only idea](https://arxiv.org/abs/2610.36520) using our probes and no value refit. This isolates the mapping. The complete published method can refit values too.

| Change to the weighted memory | Error vs weighted parent | Centered logit RMSE | Error vs original layer | Bytes in layer |
|---|---:|---:|---:|---:|
| None | 0% | 0 | 8.20% | 891,648 |
| Remove weights | 17.43% | 1.6084 | 20.05% | 884,736 |
| Shift only the retained keys | 2.92% | 0.2459 | 9.21% | 884,736 |
| Same shifted keys, compensate on each query | 1.08% | 0.0374 | 8.45% | 892,992 |
| Fit both transformations together | **0.27%** | **0.0127** | 8.21% | 892,992 |

The paired projection reduced the additional error compared with both other projections on every one of the 32 combinations. Across stories its pooled error relative to the parent was 0.25%, 0.26%, 0.26% and 0.31%. With the angular penalty, pooled error over all four stories changed from 0.2716% to 0.2699%. The change favored the penalty in 16 of 32 cases. The new reader stores **1,344 bytes more per layer** than the weighted parent here, since two vectors and two scalars per head cost more than 216 scalar weights. Removing the mask might help execution speed even so. It requires changing subsequent keys and queries.

## 3. What we can conclude

We can fit the rotary field in a way that anticipates some future questions and carry its log weights through a conventional dot product with modest local disturbance. Within this test the paired projection addresses a problem in representation. The initial act of reducing the story still dominates the measured error. A finite position shift and an analytical derivative are both useful controls. There is no evidence here of a unique advantage of derivative fitting.

The first layer is especially favorable because its pre-rotation query depends on a single vocabulary item. Later layers see contextualized states, and changing earlier layers changes the queries themselves. The confirmed inequality in §572 applies to a penalized calibration objective only. The next check is through all 36 layers against the native reader, a four-bit cache, the stronger [RMS and unequal-budget comparisons](../MATCH.md), and direct two-position fitting. Timing must include the cost of the new transforms.
