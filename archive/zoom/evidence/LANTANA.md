# Can a gradient identify which sentence changes the answer?

[Hypothesis](../LANTANA.md) · [Observations](LANTANA-INPUTS.md) · [Development choices](LANTANA-CHOICE.md) · [Evaluation contract](../LANTANA-GRADE.md) · [Paired results](../results/lantana_paired.csv) · [Threshold proof](../THEORY.md#1063-how-much-can-fixed-answer-preferences-repair)

**The gradient measured real interactions. It gave no reliable advantage for preserving negation.** Averaged across the three widths, it tied a direct summary of the same observations. It trailed the strongest competitors by 2.53 percentage points. At 224 words even fitting the best possible global answer preferences to the test key would leave it behind the leading direct method.

## What does the equation represent here?

Take a question and one literal view of a supplied passage. For every subset of its sentences, record the same reader's scores. If sentences are kept independently with probabilities $p_i$, the expected score $F(p)$ is a polynomial. Its gradient describes how adding each sentence changes the reader's answer. Integrating along the path from an empty view to the entire view gives [Owen's representation of the Shapley value](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.18.5.64). The [primary method](../LANTANA-FIELD.md) also uses how much the effect varies along the path. Total contributions reproduced the endpoint change to within $3.3\times10^{-15}$.

This is a genuine gradient of **the reader's response**. We first ran the reader on the words. The gradient here cannot replace the original reading. The computation uses exact numerical observations and no second model drawing a field. It is an exploratory test of one consequence of semantic zoom on [CondaQA](https://aclanthology.org/2022.emnlp-main.598/), with source selection already supplied.

## Can the reader get every edit right?

We fit on 1,110 development requests with passage folds. We fixed one primary method and one direct comparator before grading 7,240 other requests from 700 passages. Those questions had been used in earlier studies. The reader sees one version at a time. Every supplied version in a group must be answered correctly, including when a negation changes scope. All 89 answers outside the three supported choices count as errors.

| Complete groups out of 2,057 | 48 words | 112 | 224 | Correct at all three |
|---|---:|---:|---:|---:|
| **Integral and variation, selected** | **665** | **770** | **777** | **578** |
| Direct summary of all subsets, selected | 646 | 778 | 788 | 573 |
| Direct raw features, matched fit | 666 | 775 | 787 | 566 |
| Short calculation with the same gradient weights | 665 | 766 | 775 | 575 |
| Ordinary history with sentence counts and overlaps, best fixed on mean | 710 | 822 | 831 | 625 |
| Highest rival for each column separately | 710 | 823 | 835 | 634 |

The first two rows each recovered **2,212** of the 6,171 group and width combinations. The mean paired difference was 0.00 points [−0.96, +0.97]. The difference on getting all three widths right together was +0.24 [−0.83, +1.36]. On complete four-way groups they tied at 345 of 1,402 across all widths. One individually correct decision became wrong on expansion for 351 requests in the primary arm and 341 in the selected direct arm.

The last row reselects from 2,757 earlier alternatives and 300 new direct fits, including earlier interventions. It is a stringent diagnostic, with the column winners chosen on evaluated questions. On each of 10,000 paired passage draws we repeated this selection. The adjusted 95% intervals cover four primary endpoints.

| Gradient minus strongest rival, points | Difference | Adjusted interval |
|---|---:|---:|
| 48 words | −2.19 | [−4.32, −1.17] |
| 112 words | −2.58 | [−4.76, −1.46] |
| 224 words | −2.82 | [−4.84, −1.46] |
| Mean across widths | −2.53 | [−4.31, −1.68] |

Even requiring one rival across all widths gave −2.45 [−3.98, −1.28] on the mean. Against only the 300 new direct fits, it was −2.51 [−4.08, −1.44]. The [420 new forecasts](../results/lantana_test_votes.csv) contain 390 fits and 30 substitutions. No test refit reached the iteration cap. See [all results](../results/lantana_summary.csv) and [losses](../results/lantana_cross.csv).

**External comparison corrected 19 December.** The 37.77% result for the primary and 40.59% best local result describe 2,057 groups of all sizes. The [original consistency rule](https://aclanthology.org/2022.emnlp-main.598.pdf#page=6) counts only 1,402 complete groups. [Regrading every control](CONDA-SPLITS.md) gives 34.38% for the gradient reader at 224 words, 35.38% for the selected direct reader and 38.16% for the local maximum. [Table 3 of the external study](https://aclanthology.org/2026.findings-acl.578.pdf#page=6) reports 43.3% for few-shot Llama 3.1 70B and 34.3% for a supervised RoBERTa-large variant. Training, input budgets, prompts and answer handling differ. We cannot rank these readers under equal budgets.

## What did the additional work buy?

With just the grouped reader, the designated gradient features improved over the matched history-only fit by +3.87 [2.81, 4.96] on mean group accuracy. **That comparison gives the gradient method extra readings.** A fit with the same readings and only the signed integral beat it by 0.86 [0.36, 1.37]. With all eleven ordinary streams, the extra readings and gradient calculation together gained 1.13 [0.10, 2.19] over a matched history setting, with an adjusted interval crossing zero. Simpler uses of the same observations tied or exceeded the result.

The [105 reading blocks](../results/lantana_test_read.csv) contained 833,426 within-request sentence subsets, 113,021,007 unpadded tokens, 119,858,432 padded positions and 53,727 batches. The 28,960 ordinary readings matched. All blocks were regenerated and verified. Inference in the original pass took 12,445.8 seconds under concurrent work. The observed time for that stage cannot price a fresh end-to-end service. The other ten streams, construction and verification still cost work.

| Grouped reader inputs through all three widths | Sequences | Tokens | Relative to ordinary |
|---|---:|---:|---:|
| Ordinary, with repeated views reused within request | 25,109 | 2,627,938 | 1.00× |
| Empty, full, single sentences and omissions at each width | 116,665 | 13,094,053 | 4.98× |
| Every subset | 833,426 | 113,021,007 | 43.01× |

Replacing only the integral calculation with [the short approximation](../THEORY.md#1032-can-two-readings-per-sentence-suffice) changed [at least one sentence integral](../results/lantana_test_errors.csv) for 5,456 requests at 224 words. With the fit fixed it changed only [40 answers](../results/lantana_resolution.csv), gaining 21 and losing 16, and cost two complete groups. Across all widths the full calculation gained +0.10 points [−0.11, +0.31] in complete groups over the substitute. These small differences do not prove equivalence.

## Could answer calibration explain the loss?

At 224 words the primary answered 4,954 of 7,240 individual requests correctly. On [1,107 pairs requiring different answers](../results/lantana_changes.csv) the preferred answer moved in the right direction 894 times. Only **426** pairs had both answers correct, compared with 443 for the chosen direct comparator, a difference of −1.54 [−3.39, +0.28]. All 426 were among 938 binary reversals. Neither selected method issued a single unknown answer, even though 431 items and 157 of the required pairs needed one. Twelve more pairs included unsupported answers.

We then gave each method the answer key for a [separate, post hoc upper bound](../LANTANA-LIMIT.md). Leave all three scores frozen. Add a constant to each answer class, the same for every question. Optimize exactly over all real constants, separately for each row below. For comparison, allow *each* group or pair to have its own constants. Neither oracle is a reader.

| Primary method | Observed | Best common constants | Separate constants per group | Fix every true unknown alone |
|---|---:|---:|---:|---:|
| All groups, 48 | 665 | 703 | 1,314 | 844 |
| All groups, 112 | 770 | 802 | 1,542 | 959 |
| All groups, 224 | 777 | 820 | 1,579 | 966 |
| All groups, jointly at every width | 578 | 607 | 1,177 | 750 |
| Required pairs, 224 | 426 | 469 | 894 | 559 |
| Required pairs, jointly at every width | 314 | 340 | 648 | 438 |

**Of the 468 pairs between 426 and 894, at most 43 net successes can be gained from common constants.** Another 425 are individually feasible but competing thresholds prevent simultaneous success. The remaining 213 pairs cannot be answered perfectly even with pair-specific offsets. This bound applies to additive answer preferences. It leaves question-dependent interpretation open.

For all groups at 224 the optimum of 820 still trails the observed 835 of a direct history fit. One maximizing choice repaired 406 no answers and two unknowns while losing 277 yes answers. An oracle that fixed each true unknown individually while leaving all other decisions intact would achieve 966 groups. Detecting *which* cases lack support is very different from globally preferring one answer.

The [60 exact searches](../results/lantana_limit.csv) checked 97,530 regions in total, with recomputation from [anonymous constraints](../results/lantana_limit_inequalities.npz) and rational verification at each optimum. The table's bound on the current scores is deterministic. Resampled changes in the file condition on hindsight choices and cannot estimate generalization. [Proof and limits](../THEORY.md#1063-how-much-can-fixed-answer-preferences-repair).

**Decision.** Keep sentence removal as a diagnostic of what a reader depends on. Retire full enumeration as a candidate for cheaper repeated inference on these displays. This result gives no basis for treating finer numerical resolution as better preservation of meaning.
