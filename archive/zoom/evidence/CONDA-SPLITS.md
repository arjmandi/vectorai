# Correcting the negation comparison

**The primary reader got 482 of 1,402 complete groups right, or 34.38%, at 224 words.** Our earlier comparison put 37.77% beside external results. That percentage includes incomplete groups. It answers a valid internal question but overstates performance under the published requirement. The selected direct reader scored 35.38%, and the strongest observed local option scored 38.16%.

[Input comparison](../CONDA-SPLITS.md) · [Scoring correction](../CONDA-FOUR.md) · [Original experiment](LANTANA.md) · [Original rule, page 6](https://aclanthology.org/2022.emnlp-main.598.pdf#page=6) · [Published scores, Table 3](https://aclanthology.org/2026.findings-acl.578.pdf#page=6)

## The question that changes the denominator

For the same question, the four passages contain an original statement, a paraphrase, a change to the scope of a negation and an affirmative edit. Under the [original rule](https://aclanthology.org/2022.emnlp-main.598.pdf#page=6), a group counts only if the question is present with all four edits. A reader must get all four answers right. Consistency with any one edit uses the **same complete groups**, requiring both that edit and the original answer to be right. We had the four-way count. We needed to recalculate the three edit-level counts. Individual accuracy still includes all 7,240 items.

On the broader local question, a group passes if every **available** answer is right. That includes 655 incomplete groups. At 224 words the selected gradient reader passed 777 of 2,057 groups, the selected direct reader passed 788 and the best local control passed 835. Of the 777 gradient successes, 295 came from incomplete groups. Their 45.04% success rate lifted the overall result above the complete groups' 34.38%. We retain [both denominators and the five files](../results/conda_split_totals.csv).

## What the corrected comparison says

We [restored 92,005,920 decisions](../results/conda_four_restored.csv) at four observation stages for 3,177 settings in 12 families. Every original per-passage count, including joint success across all three widths, matched. We independently recomputed complete groups by intersecting lists of the four versions and by grouping the original rows. All counts agreed. We retained the two previously selected readers and every one of the 3,057 eligible alternatives. The rest include experimental gradient settings. No model was refit.

| Complete groups out of 1,402 | Gradient | Selected direct | Highest observed control | Gradient minus highest, points | Simultaneous 95% limits |
|---|---:|---:|---:|---:|---:|
| 48 words | 401 | 385 | 442 | −2.92 | [−5.32, −1.57] |
| 112 words | 475 | 488 | 530 | −3.92 | [−6.46, −2.29] |
| 224 words | 482 | 496 | 535 | −3.78 | [−6.31, −2.09] |
| Mean across widths | 32.29% | 32.55% | 35.83% | −3.54 | [−5.63, −2.37] |

[Counts](../results/conda_four_scores.csv) · [All paired intervals](../results/conda_four_paired.csv). We resampled the 700 original passages 10,000 times and reselected the best eligible rival for each width and draw. Simultaneous limits use a Bonferroni correction across the three widths and the mean within each comparison. This is a demanding retrospective test. The winning alternative can differ by width. Against just the selected direct procedure the mean difference was −0.26 [−1.35, +0.86] before adjustment. Both selected readers got **345** complete groups right at all three widths.

The [previous exact calibration bound](../results/lantana_limit.csv) is informative here. Even knowing the answers in advance, the best three global answer offsets could raise 401, 475 and 482 only to **427, 503 and 523**. Each maximum still trails its corresponding direct record. Correcting only the responses whose true label was unknown, with an oracle, could instead raise the last score to 615. The reader needs to distinguish when the evidence is insufficient. Raising the overall preference for one answer cannot reconcile all the cases.

## How close are published systems?

| Percent correct | Individual | All four | Original and paraphrase | Original and scope | Original and affirmative |
|---|---:|---:|---:|---:|---:|
| Gradient, 224 words | 68.43 | 34.38 | 66.41 | 47.36 | 51.07 |
| Selected direct, 224 words | 69.16 | 35.38 | 67.55 | 49.07 | 52.07 |
| Highest local result per column, 224 words | 70.52 | 38.16 | 69.40 | 51.85 | 54.56 |
| Published supervised RoBERTa-large variant | 68.5 | 34.3 | 66.4 | 47.6 | 50.1 |
| Published few-shot GPT-4o | 72.9 | 34.4 | 78.7 | 52.6 | 47.9 |
| Published few-shot Llama 3.1 70B | 77.5 | 43.3 | 83.7 | 61.8 | 54.9 |

One older number matters for interpreting the table. [The original study, Table 4](https://aclanthology.org/2022.emnlp-main.598.pdf#page=8) reports **42.18%** all-four consistency for supervised UnifiedQA-v2-3B, averaged across five seeds, and **40.02%** for its zero-shot 11B model, averaged over five splits. Even our highest 224-word control falls below these descriptive reference points. Neither percentage can identify which particular questions those systems missed.

The last three rows come from [Table 3](https://aclanthology.org/2026.findings-acl.578.pdf#page=6). Readers seeing similar four-way totals can differ sharply in their handling of paraphrases. The [prompting procedure](https://aclanthology.org/2026.findings-acl.578.pdf#page=14), supervision and passage access differ. Our experiment supplies the source and restricts output to yes, no and don't know. Unsupported references remain failures. The external release supplies data without the per-question predictions needed to confirm its exact scoring implementation, produce a paired interval or equalize budgets. These are descriptive comparisons. No matched win follows from any row.

## Can file weights explain the gap?

We compared the [original data](https://github.com/AbhilashaRavichander/CondaQA/tree/bd4857f1f2819937f1505925ad8c809544e8e5ef/data) with the [few-shot release](https://github.com/wang-zijie/commonsense_with_negation/tree/628f4b319524192c557c3295dee15b07907c85d5/data/downstream_evaluation/CondaQA). All [five files](../results/conda_split_files_check.csv) jointly contain the same 700 passages and 7,240 examples with zero changed shared fields, repeated sources across files or missing items. Each file has 140 passages. The complete groups split into 287, 291, 279, 276 and 269.

Giving all five files equal weight yields 34.33%, 35.36% and 38.14% at 224 words. [For any fixed reader, or the maximum over a fixed menu](../THEORY.md#1065-when-can-averaging-test-files-change-a-published-comparison), the largest possible change is 1.227 points for complete groups and 0.125 points for individual accuracy. Weighting alone cannot span the observed distance to 43.3%. Changing the model, examples, prompts, answer handling or completeness rule is outside that bound.

[Per-file local outcomes](../results/conda_split_files.csv) · [Paired split checks](../results/conda_split_paired.csv) · [Anonymous numerical counts](../results/conda_four_passages.npz)
