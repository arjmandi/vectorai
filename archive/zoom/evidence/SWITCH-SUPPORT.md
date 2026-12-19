# Did the full reader ever see the words it needed?

**The largest remaining barrier to selecting a good answer was access to the right passage on 27 questions.** The locator ranked the correct source fourth or later on these 27, drawn from 17 articles. Even a selector with the answer key and every span that the three adaptive runs actually bought cannot meet the one-point quality floors in at least 3,386 of the 10,000 paired article draws. Providing additional passages for only those 27 moves the optimistic ceiling from **6,614 to 9,992** draws. This test uses the labels to identify the cases and the answer candidates. A real system must pay for a way to find them.

[Plan](../SWITCH-SUPPORT.md) · [Available words bound](../THEORY.md#1068-what-if-the-words-needed-to-answer-a-question-were-never-purchased) · [Earlier stopping test](SWITCH-LIMIT.md) · [Live comparison](MACADAMIA-TIME.md)

## Give the selector every advantage

Start with the exact sentences or phrases that the 2,048 users could have received after any prefix of the 1,535 checks. Exclude all later purchases used only for statistics. Next allow every actual check's literal answer, even when the final rule would have rejected it. Finally allow borrowing across all three compact methods. Maximize F1 and correct source independently on each question, even when the two require different replies. Require all four quality floors in each draw against the same eight-read reference. Ignore the cost and the positive improvement required at equal work. These are upper bounds for choosing among the supplied words.

| Allowed words | Strict quality, at most | One-point quality, at most | Best F1 on late locator |
|---|---:|---:|---:|
| Equilibrium, terminal replies at any prefix | 5,028 | 5,605 | 52.06 |
| Equilibrium, all purchased spans and compact suggestion | 6,114 | 6,563 | 54.21 |
| Any of three methods, terminal replies at any prefix | 5,147 | 5,671 | 52.06 |
| Any of three methods, every available span | 6,178 | 6,614 | 54.21 |
| Previous row plus unchecked passages for the 27 cases | 9,987 | 9,992 | 84.45 |
| Previous row plus all remaining unchecked passages | 10,000 | 10,000 | 84.45 |

[All ceilings](../results/switch_support_limits.csv) · [Scores by tier](../results/switch_support_scores.csv). The denominator is 10,000 throughout. Resampling reweights the actual purchases on the original queue, with each article kept together. The [stopping experiment](SWITCH-LIMIT.md) instead reassigns calls to the replicated queue. Those are distinct questions. Combining their denominators or their success counts would be invalid.

The 583-check selection in the stopping experiment gave the evaluator every label and let it choose one prefix per request. It met **all** conditions on 5,605 draws at one point. Even the separate coordinate-wise maxima among those same terminal replies can clear just 5,605. There is no room to improve that draw count merely by choosing a different prefix from the original purchases. Under strict quality there is a small gap of 16 draws, between 5,012 and 5,028.

## Where did the missing evidence matter?

The hard groups are defined before grading. Late retrieval means the source appeared outside the first three of the eight retrieved passages. A late locator means it was outside the first three after reordering. Of the 27 late-locator cases, **21** were also late in retrieval. The remaining six had been retrieved earlier.

| Same equilibrium proposals plus measured spans | Questions | Best F1 before | Best F1 with all eight | Sources available before / after |
|---|---:|---:|---:|---:|
| Neither difficulty | 1,965 | 88.44 | 91.53 | 1,857 / 1,912 |
| Late retrieval only | 56 | 75.45 | 88.22 | 46 / 56 |
| Late locator only | 6 | 79.63 | 94.44 | 5 / 6 |
| Both | 21 | 46.95 | 81.60 | 12 / 21 |

[All four disjoint groups](../results/switch_support_parts.csv). With every span from all three adaptive runs, 3,364 draws still fail late-locator quality at one point. In 3,102 of those this was the only failing quality measure. Adding the missing replies on these 27 questions removes those failures. The eight remaining failures concern late retrieval. The upper bound on the late-locator F1 increased 30.24 points [14.29, 46.00] in a retrospective paired calculation. Only 17 articles contribute those cases. The interval describes possible **credit with the answer key**, not an improvement measured on users.

## What was independently checked?

We reopened both paid [eight-read deliveries](../results/macadamia_check_time_runs.csv) and verified their receipts, all 16,384 candidate addresses per run, source strings, call totals and article-level scores. The measured four outcomes matched the earlier reference across draws to numerical precision. On [all 1,535 shared addresses per method](../results/switch_support_checks.csv), the equilibrium and single-update replies matched the eight-read spans. Independent gains moved one boundary, without changing its F1. Replacing only already purchased replies changed no ceiling. Opening other addresses changed it. Both replications agree.

The [first validation](../SWITCH-SUPPORT-REPLAY.md) incorrectly required an unchanged set of purchased answers to match the answers obtained after a new allocation in each resample. We fixed the check, retained both calculations and verified all original counts. [Numerical article totals](../results/switch_support_articles.npz) retain both overlapping groups without publishing text or answers.

These results isolate a failure of access in this service. A different reranker or another full read can change which answers exist. The experiment supplies no evidence that a deployable method can find these cases cheaply, that all four independent maxima are simultaneously achievable or that a gradient-field solver would help find the missing passages.
