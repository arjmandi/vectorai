# Can we restore a missing answer class without losing correct answers?

[Plan](../CALENDULA.md) · [Proof and exact sweep](../THEORY.md#1009-what-one-unknown-answer-threshold-can-achieve) · [Prior failure](BALSAM.md) · [Group ceilings](../results/calendula_bounds.csv) · [Shared thresholds](../results/calendula_shared.csv)

**One threshold cannot close this gap.** We tested 72 fixed classifiers, each with a common adjustment to the unknown preference. At 48 words the strongest of these models could get at most **555 of 2,057 groups** completely right, even if an oracle chose its adjustment after seeing all test labels. The existing leading comparison had 564. With a single scalar across widths the best achievable worst deficit against the previous 564, 609 and 608 was 13 groups.

## Why this test is exhaustive

On each request, compare the better of yes and no against the score for unknown. If the adjustment exceeds this difference, choose unknown. Ties still go to the original binary answer. Each group can be correct only in an interval of adjustments, possibly empty. We swept every thresholded decision pattern using exact integer differences of stored scores. For example, a group that needs unknown once and yes twice will require an increase large enough for the first answer but small enough for both remaining answers.

The table describes the [development-selected history rule](../results/balsam_picks.csv). The best common threshold in each row is free to differ from the other rows. The fourth column disallows any loss of a group that was previously entirely correct. The last column also supplies the answer key and allows a different preference per question. That much freedom is a diagnostic only.

| Complete groups | Original | Best shared adjustment | Best with zero old groups lost | Best with separate adjustment per question |
|---|---:|---:|---:|---:|
| 48 words | 524 | 532 | 524 | 635 |
| 112 words | 594 | 597 | 594 | 714 |
| 224 words | 596 | 599 | 596 | 717 |
| All three widths | 440 | 440 | 440 | 524 |

For this reader, moving from 596 to 599 at the last width requires a trade. A maximizing threshold gained 13 groups and lost 10. Looking at 157 supported changes of scope involving unknown alone, a single ideal threshold could solve 34. A separate unknown shift per question could solve 102, and fully adjustable class preferences could solve 123. Some of that difference requires correcting a binary choice as well. Of **all 1,107** required changes, the best single threshold handled 297 versus 289 at zero.

## What happened when the adjustment had to transfer?

[Training](../results/calendula_prevalence_all.csv) had 647 unknown answers out of 5,832. Development had 48 of 1,110 and evaluation 431 of 7,240. There were 262 supported evaluation groups with at least one unknown target. Each adjustment was fixed numerically on development and transferred to individual requests. We used the observed frequencies as two controls without assuming the only difference between the splits was class frequency.

The [selected policy](../results/calendula_choice.csv) kept the original model and chose zero adjustment. Neither optimizing total individual correctness nor forbidding loss restored an unknown answer on that model at 224 words. Matching the fraction of unknown predictions to each reference frequency on development did restore some correct answers. It also replaced correct yes or no answers.

| Rule on the original reader at 224 | Unknown predicted | Unknown right | Correct binary answers lost | Complete groups | Scope pairs right out of 1,107 |
|---|---:|---:|---:|---:|---:|
| Zero adjustment | 0 | 0 | 0 | 596 | 289 |
| Development frequency | 334 | 92 | 135 | 587 | 293 |
| Training frequency | 875 | 147 | 411 | 540 | 274 |

With the development frequency rule, 20 of the 157 previously missed unknown transitions were fully right. This gained 12.74 points [7.91, 18.07] on that subset. But 16 of 938 binary pairs were lost, a change of −1.71 [−2.64, −0.89]. Across all 1,107 pairs, including 12 with unsupported labels, the difference was only +0.36 [−0.76, 1.49]. This distinction is why we retain every case in the assessment.

## Did the selected method win?

No. Compare 432 frozen settings and 1,091 prior entries. Reselect the best of 1,522 alternatives inside every draw. At 48, 112 and 224 the selected policy still achieved 524, 594 and 596 complete groups. The leaders reached 564, 611 and 611. Differences were −1.94 [−3.32, −1.50], −0.83 [−2.41, −0.39] and −0.73 [−2.14, −0.34] percentage points. The mean was −1.17 [−2.34, −0.98]. The adjusted lower limits across levels and mean were −3.60, −2.73, −2.45 and −2.58. The two higher counts come from distinct new direct policies, identified after scoring.

[All settings](../results/calendula_summary.csv) · [Unknown precision, recall and losses](../results/calendula_details.csv) · [10,000 paired draws](../results/calendula_paired.csv) · [Anonymous passage data](../results/calendula_passages.npz)

This is exploratory evidence on a previously examined dataset with 700 passage clusters. We kept all 7,240 decisions, 89 unsupported references, 2,057 groups and 1,402 complete quartets. The certificate is conditional on the original scores, model set and adjustment. It does not exclude a reader that gathers new evidence or learns when the text fails to settle a question.
