# Can training on edits help a reader understand negation?

[Study](../LOBELIA.md) · [Reader check](LOBELIA-PILOT.md) · [Five training runs](LOBELIA-FIT.md) · [Grading plan](../LOBELIA-GRADE.md) · [Response counts](../results/lobelia_summary.csv) · [Paired uncertainty](../results/lobelia_paired.csv)

**One direct reader raised the previous local benchmark at all three widths. The extra attention intervention made it worse.** This is an exploratory test of semantic understanding on [CondaQA](https://aclanthology.org/2022.emnlp-main.598/). Each reading starts from a supplied passage. It does not test finding a passage in a book.

## What counts as a success?

A group contains different human-written versions of one question and passage. The reader sees one version at a time. Every supplied version has to be right for the group to count. Keep all 2,057 groups including incomplete groups, and all 7,240 decisions including 89 outside the three supported labels. The same 700 underlying passages are the units for paired resampling. All five versions of the reader share the same starting English inference model, inference procedure, word limits and training budget. Only the objective differs.

| Complete groups out of 2,057 | 48 words | 112 words | 224 words | Right at all three |
|---|---:|---:|---:|---:|
| Previous maximum across 2,259 settings at each width | 564 | 615 | 614 | — |
| Individual answers | 597 | 666 | 670 | 434 |
| **Train on groups together** | **644** | 722 | **732** | **486** |
| Also reward the correct direction of change | 622 | **729** | 729 | 466 |
| Also localize that change to the edited words, primary | 599 | 670 | 671 | 442 |
| Move the localization to different words | 623 | 714 | 709 | 470 |

The grouped reader's 35.59% at 224 words and the exchange reader's 35.44% differ by just three groups. The exchange-minus-grouped interval there is −0.15 points [−1.69, +1.36]. Only **486** groups stayed entirely correct across all three displays under the grouped reader. It lost a previously correct answer during expansion for 660 individual requests. Retaining source positions alone cannot guarantee stable answers.

## Which change survived a strong comparison?

This table gives changes in the percentage of complete groups. Brackets are ordinary paired 95% limits over 10,000 passage draws, recalculating the comparator maximum in every draw. The last column gives lower limits adjusted across the three widths and the mean for the grouped comparison.

| Words | Grouped versus earlier maximum | Primary versus strongest equipped or earlier control | Grouped simultaneous lower limit |
|---|---:|---:|---:|
| 48 | +3.89 [+1.31, +5.68] | −2.19 [−3.69, −0.78] | +0.68 |
| 112 | +5.20 [+2.58, +7.05] | −2.87 [−4.67, −1.46] | +1.95 |
| 224 | +5.74 [+3.06, +7.64] | −2.97 [−4.94, −1.55] | +2.44 |
| Mean | +4.94 [+2.60, +6.52] | −2.67 [−4.10, −1.60] | +2.02 |

The grouped comparison was specified as a secondary one. The adjustment covers those four endpoints, not all experiments or the choice among readers. Relative to the prior collection, both model and training have changed. The numbers cannot identify the group loss alone as the reason. The main comparison includes four equally equipped opponents as well as the earlier 2,259. Adding 261 more refits to that pool leaves the same point leaders. Even the **upper** simultaneous limits for the primary against the extended pool are negative at every level. The proposed localization uses only the last layer's attention into the classification token during training. This result rules out a gain for that specific intervention under these conditions.

## Do we have the information needed to decide?

Two distinct checks separate failures of input from failures of decision.

1. [Exact input collisions](../results/lobelia_limits.csv). At 48 words, 333 groups include at least two identical inputs needing different answers, and another 33 include unsupported labels. Even an ideal deterministic classifier would be limited to at most 1,691 correct groups. At 112 words this upper limit rises to 1,989. At 224 words every input is distinct, leaving only the unsupported groups and a ceiling of 2,024. Including earlier displays does not change these particular ceilings. These are upper bounds. They are not achieved scores.
2. [Scope reversals](../results/lobelia_changes.csv). Among 1,107 edits that require a change at 224 words, the grouped model favored the correct assignment over swapping the answers on 874 pairs. It got both individual answers right on 429. For the exchange objective these numbers were 860 and 444. For localization they were 853 and 417. The grouped reader got only 26 of the 157 reversals involving an unknown answer completely right, despite a correct direction on 129. The 12 unsupported changes remain failures.

## Comparability and numerical checks

On the separate set of 1,402 complete quartets at 224 words the exchange model got 461 fully correct. The [original paper](https://aclanthology.org/2022.emnlp-main.598/) and [later negation study](https://arxiv.org/abs/2609.13685) use their own model budgets and reporting protocols. Our counts are local, with the original 2,057-group denominator kept throughout the primary comparison.

Every model produced 28,960 requested decisions including blanks from 25,109 sequences. There were 18,871 distinct input patterns. Repeated inputs agreed in all 6,238 checks per model. The same values were obtained under a different assignment to the batch slots. The [grouped](../results/lobelia_read_grouped.csv) and [localized](../results/lobelia_read_localized.csv) receipts include 2,627,938 active and 2,780,544 padded tokens apiece. Timings were collected with other research work in progress. Both the repeated grading and independent replay of the [passage counts](../results/lobelia_passages.npz) reproduced all 912 paired comparisons.
