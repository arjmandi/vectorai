# Why do the short and long displays fall behind?

**The leading obstacle changes with the budget.** At 48 words, broader sentence protection accounts for nearly all the difference between two layouts of the same predictions. At 224, preserving earlier words accounts for more of the difference. Even with an answer key, the current answer proposals from all six readers combined would allow fewer complete literal pointers than the best direct displays show incidentally at all three widths.

[Definitions](../GINKGO.md) · [Feasibility and decomposition](../THEORY.md#999-separating-a-physical-impossibility-from-a-reader-error) · [Full six-reader comparison](ALMOND.md) · [What the reader gets](CARAWAY.md)

## Hold the prediction fixed

These are retrospective contrasts using the earlier leading encoders, shared training at 48 and 224 and local training at 112. Compare the same independent location predictions under four placement rules. Here “original” preserves entire sentences containing the original cues. The wider rule protects additional negation, exception and contrast markers. Independent screens can replace earlier words. All four use the same three-excerpt cap, word budgets and answer pin rule.

| Complete literal alternatives on screen, of 7,830 | 48 | 112 | 224 |
|---|---:|---:|---:|
| Original cues, independent screens | 2,453 | 2,669 | 2,848 |
| Original cues, nested | 2,452 | 2,620 | 2,748 |
| Wider cues, independent screens | 2,317 | 2,565 | 2,794 |
| Wider cues, nested | 2,317 | 2,479 | 2,642 |
| Earlier address reader, wider cues, nested | 2,313 | 2,489 | 2,638 |

Averaging both orders of adding the two restrictions gives the following differences in percentage points on all pages. The 95% intervals resample complete normalized titles 10,000 times. They describe the fixed choices here. They are separate from reselecting a comparator.

| Effect on complete answers | 48 | 112 | 224 |
|---|---:|---:|---:|
| Additional sentence protection | −1.73 [−2.10, −1.37] | −1.56 [−1.87, −1.28] | −1.02 [−1.26, −0.79] |
| Preserve all earlier words | −0.01 [−0.04, 0.02] | −0.86 [−1.11, −0.62] | −1.61 [−1.94, −1.29] |

The short display always comes first, yet its filler can change when made to fit a future screen. At 224, adding nesting to the wider guard gained 38 cases and lost 190. An algorithm that simply grows the first screen discards valuable alternatives. Conversely, dropping sentence protection to recover short answers would abandon a safeguard. These counts do not test language understanding.

[Fixed gains and losses](../results/ginkgo_eval_contrasts.csv) · [Paired decomposition](../results/ginkgo_eval_effects.csv)

## How many opportunities remain?

Give a diagnostic search the reference. Require all literal components of one accepted annotation at their original positions. Use the same word budget and up to three excerpts. There are 3,340 literal positives and 4,490 other rows. The latter remain in all main rates. Apart from the first two rows, these upper bounds use the wider guard. The crop rows require that one input crop includes all answer words. Context may grow beyond it.

| Ceiling or measured result | 48 | 112 | 224 |
|---|---:|---:|---:|
| Measured best direct screen at each width | 2,453 | 2,669 | 2,848 |
| Whole sentences everywhere, with key | 2,093 | 2,719 | 3,069 |
| Any location on the page, with key | 2,914 | 3,058 | 3,191 |
| Within the first four crops, with key | 2,223 | 2,349 | 2,481 |
| Within the first eight, with key | 2,519 | 2,650 | 2,786 |
| Within all 16, with key | 2,705 | 2,839 | 2,973 |
| Exact pointer from the address reader's proposals, with key | 2,296 | 2,400 | 2,522 |
| Exact pointer from all six lists, with key | 2,399 | 2,512 | 2,638 |
| Entire answer and supporting passage from one annotation, with key | 556 | 1,835 | 2,802 |

Showing the words anywhere and naming the right answer are different outcomes. A fixed proposal selector cannot point outside its vocabulary of locations. Comparing its best possible literal pointers with **visibility** on a direct screen is a capacity test, not a head-to-head answer score. It shows where additional positions are necessary if every visible answer is to be identified. The gaps for the six-reader union against the reselected direct display are −0.69 [−1.30, −0.19], −2.01 [−2.60, −1.50] and −2.68 [−3.22, −2.21]. Eight input crops cannot supply the entire last screen's advantage under the one-crop requirement, even with a key.

The direct leaders have **121, 84 and 45** hits that are physically impossible under the wider guard. On **582, 473 and 388** other pages a wide screen could get a hit the leader missed. Even retaining *every attainable* direct hit, a new policy would need **122, 85 and 46** of those opportunities for a point lead. Every additional lost hit costs another win. A statistically convincing lead requires more.

The title aggregates reproduce 2,046 historical displays. Each paired comparison to a strongest rival reselects from 1,306 direct methods or 856 matched direct methods on each draw. All answers, sources and thresholds are the earlier releases. This exploratory calculation never serves an oracle choice to a reader.

[Complete accounting](../results/ginkgo_eval_summary.csv) · [All limits](../results/ginkgo_eval_caps.csv) · [Reselected comparisons](../results/ginkgo_eval_paired.csv) · [Anonymous title counts](../results/ginkgo_eval_titles.npz) · [Selection pages](../results/ginkgo_val_summary.csv) · [Reproduce](../REPRODUCE.md#oc-separate-answer-space-and-layout-constraints)
