# How much of the saving survives a stronger competitor?

**On 30,000 prior questions the best mixture of 1,908 fixed entries needed 2.33 times as many passage evaluations as the primary reader to meet the four mean quality limits. It needed 2.74 times as many as the secondary lexical reader.** Both had higher F1 at equal work on all three original panels. On SQuAD development the equal-work differences disappeared. On adversarial questions both readers spent more and lost F1.

[Why repeat this comparison?](../YARDSTICK.md) · [The two readers](OVERTAKE.md) · [Mathematics](../THEORY.md#685-giving-a-fixed-reader-every-proposed-starting-order) · [Rebuild](../REPRODUCE.md#hk-enlarge-the-fixed-comparison)

## What changed?

The previous 108 fixed entries used several starting orders but omitted the one used by the most economical secondary method. For the new comparison every combination of its five kinds of input, eight rank premiums and five terminal multipliers is available at each depth from zero through eight. The competitor can mix these 1,800 rules with all 108 earlier ones. It can rank passages differently for every question using any of the corresponding free observations. It must choose the number of paid reads independently of each question. It cannot change which passages it reads in response to a paid result.

None of the adaptive prices or decisions was changed. We checked the recorded order and quotation of every new fixed prefix against an independent maximum over its purchased set, and all 18 overlapping fixed policies against the earlier receipts on each of five panels. The entry count includes duplicates. It is the size of the stated search, with no claim that these are all possible fixed models.

## Comparison 1 · What is the least work for four quality requirements?

The limits are a one-point loss against eight reads in overall F1, correct source selection and F1 on each of the groups with low initial source rank in retrieval or in the locator. The fixed minima are exact for the sample means and the menu. The two adaptive methods were chosen on a separate design sample and are included with their actual work here, even when a quality check fails.

| Questions | Previous fixed | All fixed | Field reader | Fixed ÷ field | Lexical reader | Fixed ÷ lexical |
|---|---:|---:|---:|---:|---:|---:|
| Original 1 | 6.005 | 4.234 | 1.650 | 2.57 | 1.399 | 3.03 |
| Original 2 | 4.990 | 3.778 | 1.716 | 2.20 | 1.446 | 2.61 |
| Original 3 | 4.217 | 3.091 | 1.548 | 2.00 | 1.332 | 2.32 |
| **Original three pooled** | **5.037** | **3.811** | **1.638** | **2.33** | **1.392** | **2.74** |
| SQuAD development | 3.555 | 2.612 | 1.950 | 1.34 | 1.654 | 1.58 |
| AdversarialQA | 1.346 | 1.216 | 4.363 | 0.28 | 3.896 | 0.31 |

The third field ratio before rounding is **1.9963**, just below two. Both adaptive methods passed the four ordinary limits on each original panel and the pooled uncertainty test. Neither passed all four uncertainty checks on a single 10,000-question panel by itself. On the two transfer sets the field reader passed the uncertainty checks. The lexical reader missed the adversarial source threshold after accounting for uncertainty. The results are descriptive on familiar data. Reporting the lexical reader separately reflects an exploratory choice among many variants.

The pooled fixed optimum uses only orders based on the exponential field. It buys three passages 18.86% of the time and four otherwise. On the adversarial questions the optimum buys just one 78.39% of the time and two otherwise. The full reader has much lower quality there, so preserving most of its performance is a different target from giving the right answer reliably.

[Fixed minima](../results/yardstick_limits.csv) · [Active policies](../results/yardstick_shares.csv) · [Cost certificates](../output/yardstick-fixed.json) · [Article totals](../output/yardstick-totals.npz) · [Service checks](../results/yardstick_service.csv) · [Adaptive quality tests](../results/overtake_decision.csv)

## Comparison 2 · Which answer is better at the same work?

At each reader's mean cost, optimize overall F1 for the fixed competitor without the other quality requirements. Recompute the best mixture from scratch on each of 10,000 paired article resamples. A mixture allowed to spend less can keep the saving. Positive differences favor the adaptive reader. Values are F1 points with central 95% resampling intervals.

| Questions | Field reader minus fixed | Lexical reader minus fixed |
|---|---:|---:|
| Original 1 | +0.755 [0.319, 1.065] | +1.320 [0.966, 1.578] |
| Original 2 | +0.885 [0.446, 1.228] | +1.449 [1.082, 1.803] |
| Original 3 | +0.952 [0.550, 1.223] | +1.686 [1.192, 2.016] |
| **Original three pooled** | **+0.886 [0.654, 1.076]** | **+1.521 [1.287, 1.725]** |
| SQuAD development | −0.022 [−0.398, 0.295] | −0.006 [−0.460, 0.353] |
| AdversarialQA | −0.652 [−1.499, −0.254] | −1.262 [−2.079, −0.868] |

On the original three the best fixed one-read F1 was 82.704 and the best two-read F1 was 84.848. Using the latter for a share of 0.3922 gives 83.545 at the lexical reader's allowance. The reader achieved 85.066. For adversarial questions, buying only the three strongest passages under an order based on word counts scored 25.958, above either adaptive result despite costing fewer reads. A reader must recognize circumstances where more verification is unhelpful.

[Best answer at each depth](../results/yardstick_depths.csv) · [All comparisons, including the earlier settings](../results/yardstick_envelope.csv)

The one-read uncertainty criterion remains unmet. The demonstrated reduction in passage evaluations does not establish a corresponding reduction in elapsed inference time. The fixed competitors also have different costs of preparing features. Their ranking by time remains an empirical question.
