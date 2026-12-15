# Can we save computation by making only decisive parts of a field more precise?

**Yes for deciding which forum posts to inspect.** A coarse field and a test for when to refine it recovered every one of the 116,673 purchases in a numerical reference run. Timing priority calculations and allocation together gave 1.88 versus 4.53 seconds, a 2.41× improvement [2.37, 2.45] on 10,901 questions. Supplying the network's suggestion as a starting point added time. If a buyer can tolerate a different receipt, a simpler direct priority is much faster still and has a slightly better retrieval score. These are three different objectives.

[Original field network](BRUSH.md) · [First repair](../TIERS.md) · [Threshold plan](../RANK-BOUNDS.md) · [Refinement plan](../RANK-REFINE.md) · [Selection](../output/brush/rank.json)

## 1. Scientific question

Imagine comparing a second post about a programming error with one already in view. A detailed review pays when a plausible result can move the second post above a rival. The useful resolution depends on where that rival might be. For a specified possible rival score, the expected benefit of reviewing the post is a continuous piecewise linear function. It peaks at the post's current score. It can be evaluated without drawing review results.

For each of 32 posts, mix the laws of the first through tenth best **other** scores with weights equal to the drop in discount after each rank. Draw a common reveal probability uniformly, then inspect each rival independently with that probability. The resulting mixture has an exact cumulative distribution function computed by the same counts as the [exact integral](../THEORY.md#229-integrate-every-ranking-derivative-by-counting-crossings). The expected value of the peaked function under this mixture is the integrated gradient. The [derivation](../THEORY.md#234-a-probability-measure-for-the-value-of-one-review) treats impossible observations and equal scores directly.

One cell groups several score heights. A difference of cumulative probabilities gives the cell's mass exactly. Evaluate the peaked function at both endpoints. Its minimum is the smaller value, and its maximum is the larger value unless the peak lies inside. Multiplying the extreme values by the mass brackets the contribution. Refinement tightens the interval, down to exact integration when all heights are separate. A simple estimate of how many posts might reach a score helps place boundaries. It does not enter the proof. At equal resolution 128, the proposed spacing left **3,578** potentially contested questions versus 8,073 for uniform counts, 9,441 for spread and 10,895 for mass alone.

| Nominal groups | Calculated cells | Questions with different purchases at midpoint | Questions possibly involved in a reversal | Unresolved queues out of 223 |
|---:|---:|---:|---:|---:|
| 1 | 10,901 | 7,323 | 10,901 | 223 |
| 16 | 174,416 | 1,570 | 10,876 | 223 |
| 64 | 680,643 | 362 | 7,565 | 222 |
| 128 | 1,221,164 | 101 | 3,578 | 215 |
| 256 | 1,832,357 | 43 | 1,023 | 148 |
| 512 | 2,322,615 | 4 | 212 | 59 |
| Every distinct height | 5,930,144 | 0 | 0 | 0 |

[All resolutions and methods](../results/rank_mesh_test.csv). There are 544 positive score events per question in this experiment. Cells can be empty, so nominal resolution is an upper bound. The fixed-grid check treats more bins than events as an exact request. An independent 16-node quadrature reference differed by at most $6.26\times10^{-16}$ from the all-height answer. No sampled envelope missed by more than $10^{-10}$. A small numerical margin is tested empirically. Mathematical bounds in real arithmetic do not constitute an independent proof of floating-point rounding.

## 2. Architecture and purchasing

Divide the queues into groups of up to 50. The budget of each group is half the input tokens needed for the original first 16 reviews of all its questions. Order offers by gain divided by the square root of the fee, take those that fit, and keep looking after an unaffordable offer. Gain depends on the entire field. The observable result here is the **set** purchased.

For any suggested set, give its members their worst possible priorities and outsiders their best. If even then every outsider is too expensive when it arrives, the whole set is stable at every admissible priority. Members are affordable because their total cost fits. The first changed decision, if any, must therefore be an affordable outsider, which contradicts the test. Conversely, an affordable outsider in this worst order disproves stability over the independent box. [Proof including ties](../THEORY.md#233-an-exact-stability-test-for-greedy-purchasing-with-skips).

The implementation marks possible challengers and any accepted items with which they could trade places. Double the resolution only on affected questions. Keep old cumulative probabilities at every retained boundary. A previously resolved question can come back into play because another question competes for the same budget. If the box is still inconclusive after the last stage, evaluate the integrated gain directly on that question. [Proof of termination](../THEORY.md#235-refine-an-enclosure-only-where-the-receipt-could-change).

## 3. Engineering result

Time 45 configurations on Android, Physics and Webmasters. The [fastest by the specified rule](../results/rank_select.csv) started at 64 groups and doubled up to 2,048. Evaluate on the remaining nine forums, where the effects of earlier policies were already known. Use five complete runs per community in randomized order, one CPU thread, median per community, and 5,000 paired resamples of the nine communities for the ratios. These intervals describe variation across forums, conditional on the observed timers and background work. The initial prior vectors and costs were already available. All methods pay for producing the priority, making a feasible decision and returning the mask.

| Calculation | Seconds | Speed relative to crossing | Questions with changed purchases | Changed winning post |
|---|---:|---:|---:|---:|
| Every score separately | 5.475 | 0.83× | 0 | 0 |
| Direct crossing counts | 4.530 | 1.00× | 0 | 0 |
| 64 then immediate exact fallback | 4.142 | 1.09× | 0 | 0 |
| 512 then immediate exact fallback | 2.621 | 1.73× | 0 | 0 |
| Double, discard previous calculations | 2.858 | 1.59× | 0 | 0 |
| Double, network proposal and reuse | 2.255 | 2.01× | 0 | 0 |
| **Double, midpoint and reuse** | **1.880** | **2.41×** | **0** | **0** |
| Two-node quadrature | 9.379 | 0.48× | 293 | 1 |
| Network alone | 0.273 | 16.62× | 2,609 | 83 |
| Prior alone | 0.034 | 134.11× | 7,323 | 243 |

[Totals](../results/rank_pay_test.csv) · [Each timing](../results/rank_timing_test.csv) · [Community breakdown](../results/rank_detail_test.csv) · [Initial prior computation](../results/rank_preparation_test.csv) · [Module loading](../results/rank_setup_test.csv)

**Where the saving came from.** Revisit 7,605 questions but fall back to direct crossing counts on just two. Both were from TeX. Evaluate 1,313,904 new cumulative vectors, about 22.2% of the full 5,930,144, across 2,408,845 visits. Reusing the earlier answers alone improved the timer by 1.52× [1.50, 1.54]. The midpoint at the first resolution had 362 questions with different purchases. A clipped neural proposal instead had 1,463. With the latter proposal 8,352 questions needed refinement. The exact final choices cost 15,714,126 review tokens and preserved all full rankings. No model invocation to read these tokens belongs in the selection timer.

**Where to use this result.** It is a useful exact implementation for experiments in which the integrated-gradient receipt is part of the output contract. Mean nDCG at rank 10 across forums was 35.58 for that receipt, 35.64 for the network alone and 35.65 for the prior. If retrieval quality is the goal, the cheaper alternative remains compelling. At the observed rates a machine spending more than 0.77 additional seconds doing the same other work in both systems would already lose the 2× advantage of the verified method over crossing counts. In particular 4.530 divided by 1.880 concerns a small decision step, not the whole process.

## 4. What failed before this proof?

We first exploited another property. For two distinct levels of prior probability, the integral is piecewise linear in their ratio after an overall rescaling. The breakpoints are known from the observation laws. A [71,292-byte table](../results/tier_compile.csv) with 138 breakpoints for each of 31 splits cost 0.172 seconds to build. A second table with 13 slices of the derivative used 961,220 bytes and 2.304 seconds. On 1,024 new two-level examples the hybrid calculation took 0.00175 seconds versus 0.04096 seconds for crossing counts, with maximum coordinate error below $10^{-16}$. Roughly 4,500 such equations would recover build time under these rates. Picking a different member of an exactly tied group can still occur at floating precision.

We tested a tolerant approximation and a rule for referring unusual priors to exact counting. That reduced worst total-gain error on a previous stress panel from 0.2158 to 0.000058. On new perturbed, multi-level and sparse cases it still reached 0.1070, 0.0906 and 0.1198. None of the 10,901 real priors used the specialized route. This is a distribution-specific optimization.

A [separate bound](../THEORY.md#231-a-rank-field-is-piecewise-linear-in-its-encoded-information) on the distance to the nearest two-level prior was valid but too loose. It marked every candidate in every question, forcing 10,901 recomputations and 5.14 seconds against 4.63 for direct calculation. The sharper proof above solved the numerical problem by bounding uncertainty **at the rival thresholds**.

[All estimates](../results/tier_summary.csv) · [Stability audit](../results/tier_cert.csv) · [Unseen problem shapes](../experiments/tier_cases.py) · [Corrections](../CLARIFICATIONS.md) · [Repeat these runs](../REPRODUCE.md#av-table-lookup-and-adaptive-numerical-precision-for-a-review-queue)
