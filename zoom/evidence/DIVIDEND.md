# Can a better first answer save verification?

**Yes, by a small amount against the earlier adaptive reader.** The new primary rule used 31,273 full passage evaluations for 30,000 questions. It saved 1,002 relative to the strongest earlier qualifying adaptive result. It also needed 19,542 additional small-model calls. It fell short of one full evaluation per question. Its advantage against fixed policies reversed on adversarial questions.

[Fit design](../DIVIDEND-FIT.md) · [Decision design](../DIVIDEND.md) · [Earlier reader](RESCUE.md) · [New quotation model](FEATHER.md) · [Proofs](../THEORY.md#717-three-different-values-of-replacing-a-quotation) · [Rebuild](../REPRODUCE.md)

## A first decision that depends on the price

Eight paragraphs compete. The previous locator and an independent estimate give a probability $p_i$ for each address, with the remaining mass reserved for a missing source. Give the locator-informed estimate three quarters of the weight on the log odds scale. Choose the most probable address $j$ for one inexpensive answer. Give an address two extra units of weight for ranking fourth or worse in retrieval and eight extra for ranking fourth or worse under the locator, on top of a base of one.

At the chosen address the small [equilibrium reader](FEATHER.md) can quote a span. Estimate $g$, the average positive change in word F1 from replacing its answer with the full reader's, and $h$, the average harm. Train both on correct sources. The main rule uses $r=(g+\max(0,g-h))/2$. Its opening score is
$$
R=\sum_{i\ne j}p_i w_i+p_j w_j r.
$$

Spend on full reading if $R>0.07432544$, with later reads priced at 0.08838835. Use the same subsequent search and return rules as the earlier comparison. When the first sum already exceeds the opening price there is no need to run the new model. A reader that buys must use a purchased answer. This [identity](../THEORY.md#718-exactly-when-a-quotation-may-be-skipped) saved 10,458 potential small-model calls on the original pool. We verified all selected actions against the eager calculation on the design set.

The nine predictors use 90 features and 192 trees each. Each quotation model contributes a shortfall forecast fitted on 9,535 cases and separate forecasts of gain and harm on 2,980. On the 2,780 correctly located design questions the equilibrium reader's mean predicted gains and harms were 0.1853 and 0.0107, compared with observed 0.1892 and 0.0137. Small differences in the means do not establish accuracy on each difficult group.

[Fit sizes](../results/dividend_fit.csv) · [Design predictions](../results/dividend_calibration.csv) · [Selection](../results/dividend_selection.csv) · [Acquisition records](../results/dividend_actions.csv)

## How much work under the quality constraints?

Compare with all eight full evaluations. No metric may lose more than one point. The four metrics are word F1, annotated paragraph hit, F1 when retrieval placed the right source fourth or worse and F1 when the initial locator did the same. The fifth requirement limits mean full reads to one. Each lower estimate uses the first percentile of 10,000 paired article resamples. For cost use the 99th percentile. We counted all 30,000 questions for the overall measures, 1,244 for late retrieval and 480 for the low locator. The latter groups can overlap.

| Primary rule, original pool | Level | Change vs eight | Lower estimate for change | Requirement |
|---|---:|---:|---:|---|
| Answer F1 | 84.83 | −0.65 | −0.90 | Pass |
| Source hit | 91.37 | +0.19 | −0.09 | Pass |
| F1 on late retrieval | 70.90 | +5.45 | +2.86 | Pass |
| F1 on low locator | 59.51 | +4.05 | +0.35 | Pass |
| Mean full reads | 1.0424 | | Upper estimate 1.0931 | Miss |

There were **6,562 questions with no full reads**, 19,645 with exactly one and 3,793 with more. Only 65 used all eight. Of 19,542 cheap proposals, 12,980 preceded a full purchase. The higher F1 on the two difficult groups reflects different final decisions from the exhaustive reference. We do not require the same span as exhaustive reading. The procedure matched the exhaustive answer under the recorded equality test on 91.70% of the pool.

## Two different fixed comparisons

We gave fixed strategies all 5,508 prior alternatives and five new zero-read choices. They can randomize independently of the question. The **least work** column minimizes average full reads while satisfying all four quality constraints on the observed means. The **equal work** column instead maximizes mean F1 at the new rule's average number of full reads. The latter has no group constraints. The strongest comparison is recomputed for each resample.

| Collection | Primary reads | Least work, fixed | F1 vs best fixed at equal work, 95% interval | All four lower checks |
|---|---:|---:|---:|---|
| Original 1 | 1.0339 | 2.7393 | +0.44 [0.04, 0.94] | No |
| Original 2 | 1.0771 | 1.9521 | +0.79 [0.37, 1.17] | Yes |
| Original 3 | 1.0163 | 1.9456 | +0.84 [0.31, 1.44] | No |
| **Original pooled** | **1.0424** | **2.2704** | **+0.69 [0.42, 0.94]** | **Yes** |
| SQuAD development | 1.1683 | 1.4261 | −0.05 [−0.60, 0.42] | No |
| AdversarialQA | 2.3140 | 0.8472 | −1.44 [−1.95, −0.97] | No |

The pooled **2.18× ratio** applies to full reads against this finite fixed menu at observed quality. It is not a measured acceleration. The fixed strategies already beat the new policy by both measures on AdversarialQA. The fixed minimum there fell from 0.8747 to 0.8472 with the new options. All four point checks passed on all five underlying panels, including that one. Low F1 for the exhaustive reference makes comparisons against it alone misleading.

[Exact minimum](../results/dividend_limits.csv) · [Optimal mixtures](../results/dividend_shares.csv) · [Equal work](../results/dividend_envelope.csv) · [Intervals](../results/dividend_intervals.csv) · [All policies](../results/dividend_summary.csv) · [Decisions](../results/dividend_decision.csv)

## What is the new model itself worth?

With the same prices, location choice and rank protection, using the old locator's quote took **1.0900** full reads and offered 0.096 more F1 points. The one-update quote took 1.0510 and changed F1 by less than 0.001 points. The equilibrium model thus saved **1,426 reads** relative to the old quote and **258** relative to one update across the original 30,000 questions. The 95% interval for its F1 change against the old quote was [−0.172, −0.023], against one update [−0.077, 0.075]. Using the simpler signed-gain estimate saved 325 more full reads at an additional 0.068-point F1 loss. This is a trade between uncertainty, quality and cost.

At equal other costs, each additional quotation must cost less than **7.30% of one full read** to improve speed over the old quote at the same prices. Against the prior best qualifying adaptive policy, the saving allows only 1,002 / 19,542 or **5.13%**. Against the fixed minimum, a twofold speedup leaves just 0.1855 full-read equivalents per question to cover common work plus twice the additional work, under the [simple additive cost assumptions](../THEORY.md#719-how-cheap-must-the-new-model-be). Batched execution and variable lengths need actual timing.

## How close did the alternatives come?

Of 5,328,000 price settings on the 3,072 design questions, 326 satisfied the ordinary four mean limits at or below one read. None did so with either stronger design safeguard. We kept the preselected primary. Of 120 new adaptive entries, including shared-price controls, eight met all five pooled means and 38 passed the four pooled lower quality tests. **None passed all five uncertainty tests** on any panel. The least expensive alternative passing the four pooled lower tests used 1.0316 reads. Selecting it after seeing these results would require a fresh validation.

[Price sweep](../results/dividend_sweep.csv) · [Paired decisions](../results/dividend_paired.csv) · [Replay](../experiments/dividend_report.py)

These are exploratory reuses of earlier panels. Predictions and full responses were archived offline. We charge only proposals and full reads consumed by the simulated policy. The archive includes much more work. Source and model preparation, query encoding, eight-way search, the additional quotation and the resulting batching delays all belong in the eventual device test.
