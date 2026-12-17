# Correcting a numerical comparison changed the recommendation

[Reason for the retest](../REDWOOD.md) · [Earlier experiment](JUNIPER.md) · [Identity](../THEORY.md#881-centering-the-adjacent-velocity-before-taking-conditional-expectations) · [All measured proposals](../results/redwood_scale.csv)

**Use the centered calculation as the comparison for deep graphs.** The first extrapolation appeared to struggle at depth. Centering the computation before summing eliminated all its numerical rejections and reversed the comparison on all four deep graphs. At 2,048 levels and 16 proposals the ordinary update produced a ratio of 3.329, the exponential update 1.011 and the stable extrapolation **1.007**. One is optimal. The hypothesis that the exponential update would at least halve the remaining gap against both controls failed.

## The defect in the comparison

Each step changes a probability by an amount proportional to how far its conditional leverage sits above the average. That average is 63,489 on the largest graph. Subtracting nearly equal large numbers after summing thousands of terms introduced a small error in the total probability change, which should always be zero. A tiny inconsistency in one step could become significant in the next. A check of the total mass then rejected the proposal. This saved time by skipping the following determinant calculation.

An [instrumented replay](../results/redwood_replay.csv) reproduced all 252 saved checkpoints. Across all fourteen graphs, 69 of the old extrapolation trials failed the pair probability check, including 45 on the four deep graphs. The largest spurious total change per unit step was about $10^{-5}$. On three failures, the caller also halved the requested step instead of the smaller step actually attempted. The exponential implementation had four errors in the trace and rank check. Its arithmetic was retained as the comparison.

We now subtract a separate average at each transition **before** computing the conditional sums. We propagate the proposed probabilities forward in their conditional form, with strict checks that the original support and numerical values are preserved. The step-size rule uses the attempted value. In exact arithmetic the updates are identical wherever both succeed. On all fourteen graphs, the new rule's largest spurious total change per unit step was $2.78\times10^{-14}$ or less. Its largest individual correction was below $1.29\times10^{-16}$. All 512 [independent small-graph checks](../results/redwood_check.csv) passed for 9,448 paths with maximum recorded error below $4.62\times10^{-14}$.

## How large is the difference?

The table shows peak leverage divided by rank. Entries use the most recently accepted state at the given proposal count. A failed trial still costs one proposal. The hybrid spends two attempts on the centered calculation and the rest on exponential updates.

| Depth | Ordinary at 16 | Exponential at 16 | Centered at 16 | Hybrid at 16 | Exponential at 32 | Centered at 32 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2.42325 | 1.01899 | **1.00863** | 1.01213 | 1.00380 | 1.00192 |
| 512 | 2.92211 | 1.02095 | **1.00788** | 1.01133 | 1.00244 | 1.00248 |
| 1,024 | 3.13449 | 1.01474 | **1.00733** | 1.00989 | 1.00477 | 1.00234 |
| 2,048 | 3.32857 | 1.01113 | **1.00717** | 1.01045 | 1.00351 | 1.00298 |

At 16 proposals, the median *paired* ratio of centered to exponential excess above one fell to **0.476**, versus 6.485 with the earlier extrapolation. Its reciprocal comparison can differ for an even sample. The exponential update beat the ordinary one on all four, but lost to the stable extrapolation on all four. The exponential update won one of the four at 32 proposals. The centered control had no numerical failure in 448 proposals. It still rejected some trials because the increase was too small. On the four deep graphs it accepted 36 of the first 64 proposals. The exponential rule accepted 32. [Aggregate counts](../results/redwood_summary.csv) · [Direct comparisons](../results/redwood_paired.csv)

## When can we stop?

The determinant generally improves when we accept a step. The peak ratio can rise. For example, on the 512-level graph the exponential rule reached 1.01489 at proposal 14 but finished at 1.02095 at 16. The solver can stop at an observed certificate or save the design with the best certificate so far.

| Rule | Seconds through 16 proposals | To below 1.10 | To below 1.05 | To below 1.02 |
|---|---:|---:|---:|---:|
| Ordinary | 12.26 | Never | Never | Never |
| Centered | 13.84 | 4.68 | 7.33 | **9.04** |
| Exponential | 13.65 | 7.05 | 8.97 | 10.94 |
| Hybrid | 13.71 | **4.37** | **6.03** | 10.18 |

Times sum over the four deep graphs and include initialization. Never means none reached the threshold in 32 trials. See [measurements for each graph](../results/redwood_threshold.csv). This is one run per artificial shape. The hybrid can be useful for looser tolerances, but these differences need repetition before making a hardware recommendation. The [real three-level menus](JUNIPER.md) worked well with the ordinary step. The [text comparison](HICKORY.md) did not find a meaningful gain from these more carefully designed weights. The improvement here is the price of reaching a numerical coverage certificate.
