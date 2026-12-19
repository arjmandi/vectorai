# Can we keep every complete supporting passage while improving the view?

**Yes, relative to a fixed starting layout.** Across all 7,830 Natural Questions requests the new planner kept every complete marked passage the earlier layout showed and added 8, 15 and 14 at the three widths. The mean gain in complete text answers was +0.18 points [0.03, 0.33]. The direct regression tied the expanded regression. Even with the answer key, the current choices subject to these commitments cannot beat the strongest unconstrained direct rules.

[Why preserve context?](TARRAGON-ENGLISH.md) · [Plan](../SAFFRON.md) · [Frozen choices](../SAFFRON-PATH.md) · [Proof and limits](../THEORY.md#971-retaining-full-source-passages-along-an-optimal-nested-path)

## How can a system protect evidence it cannot identify?

The unmarked page includes a public list of candidate passages. Start with the [trained nested layout](TARRAGON.md) that already shows substantial context. At each width keep **every** publicly listed passage completely visible there. Require the exact same source positions, regardless of which one might turn out to be correct. Also retain each visible component of either accepted literal pointer. The planner still has room to replace unrelated words or partial passages. For the new path, it must retain every word between successive widths. It can always keep the original layout.

There were 7,551, 24,065 and 67,137 complete candidate obligations at the three widths, including repeats. There were 3,669, 3,846 and 4,114 pointer component obligations. We tracked 6,746 public entries with no representable word support across the collection. The guarantee covers nonempty representable intervals. It cannot certify the meaning of arbitrary text, protect omitted evidence, or preserve every partial answer.

## What reached the page?

| Width | Complete answers, old → new | Gained / lost | Whole passages, old → new | Gained / lost | Answer with matching passage, old → new |
|---|---:|---:|---:|---:|---:|
| 48 | 2,218 → 2,239 | 67 / 46 | 319 → 327 | 8 / 0 | 269 → 273 |
| 112 | 2,483 → 2,502 | 37 / 18 | 1,489 → 1,504 | 15 / 0 | 1,182 → 1,193 |
| 224 | 2,723 → 2,726 | 17 / 14 | 2,781 → 2,795 | 14 / 0 | 2,133 → 2,139 |

Correct visible literal decisions stayed at 824, 867 and 929. The independent grade checked exact positions on every page, and found zero missing promised passages, missing pointer components, nested-word losses or wide-boundary violations in the primary. A human answer that appeared in a partial passage without a correct issued pointer could still disappear. These losses relative to a *different* display at the same width are shown above.

The overall gain in complete text answers hides variation. Paired changes at 48, 112 and 224 were +0.27 [0.00, 0.54], +0.24 [0.06, 0.43] and +0.04 [−0.10, 0.18] percentage points. The mean whole-passage improvement was +0.16 [0.11, 0.21]. Use 10,000 paired normalized-title resamples of 6,930 titles. The outcome denominator stays at all 7,830 questions.

[Choices](../results/saffron_eval_choices.csv) · [All changes](../results/saffron_eval_screens.csv) · [Paired uncertainty and joint upper bounds](../results/saffron_eval_paired.csv)

## How far can a better score take this design?

Deduplicate each screen actually using at most three excerpts among the 520 trained-reader policies. The menus contained 347,474, 426,409 and 353,107 distinct choices in total across requests. We constructed weighted features using the full interval distribution, including mass below the planning cap. We learned pairwise differences on the 887 selection pages with 36 bounded features and a ridge penalty of $10^{-4}$. The comparison regression omitted the two equilibrium columns. Both used the same menu, including layouts that required the solve to generate. Their tie is evidence about the scoring step only. This experiment measured no service saving.

| Complete text answers | 48 | 112 | 224 |
|---|---:|---:|---:|
| Primary regression with commitments | 2,239 | 2,502 | 2,726 |
| Best direct scores with same commitments | 2,249 | 2,502 | 2,731 |
| Best direct with nesting and wide guard | 2,285 | 2,529 | 2,771 |
| Best direct scores by width across both studies | **2,416** | **2,635** | **2,832** |
| Answer key, nested with all commitments | 2,399 | 2,591 | 2,796 |
| Answer key, nested with just pointer commitments and guard | 2,546 | 2,769 | 2,976 |
| Answer key, nested with just wide guard | 2,561 | 2,786 | 2,985 |

All comparisons reselect the rival inside each paired draw. The broad direct winners broke the wide boundary rule 1,365, 1,188 and 1,160 times and the later winners lost earlier words 2,274 and 2,576 times. They remain in the comparison. The primary trails those choices by 1.77 [1.52, 2.10] points on average. It also trails the best direct rule restricted to the same commitments by 0.06 [0.03, 0.18] points on average.

The last three rows come from a separate analysis after sealing the predictions. Even perfect ranking under **all** current commitments misses the broad direct counts by 17, 44 and 36. Increasing the sophistication of the ranking alone cannot close those gaps. Removing just the whole-passage commitments would restore 147, 178 and 180 possible hits inside this menu at the risk of losing evidence. A more useful intervention is to test how often **new** legal placements could keep the same promises and show the answer, then improve which evidence the starting layout selects. This limit applies to this finite menu. It is not a universal bound on semantic zoom.

[Fit coefficients](../results/saffron_weights.csv) · [Planner](../src/saffron.py) · [Independent source checks](../src/saffron_grade.py) · [Anonymous title counts](../results/saffron_eval_groups.npz)
