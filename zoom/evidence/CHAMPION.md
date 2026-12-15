# Can we cancel a planned check?

**Yes, but cancellation alone saved relatively little time.** On 10,000 different questions, the decision to withhold some of the earlier reader's calls reduced the measured time from 46.86 to 45.33 seconds. A separate inexpensive policy finished in 43.72 seconds with slightly higher answer F1. The limiting factor was the set of sources the system had permission to inspect at all.

[Study plan](../CHAMPION.md) · [Prices and discretization](../CHAMPION-PRICES.md) · [Decision rule](../THEORY.md#197-when-is-a-cheap-source-span-likely-to-be-the-final-answer) · [Selection](../results/contest_selected.csv)

## What is the decision?

The earlier inexpensive network proposed up to eight spans. Its budget rule at 128 verifier tokens on average commissioned a smaller set of costly checks. We asked what it was worth to open **one more of those commissioned spans**, given the replies so far. The procedure can stop at an existing quote without buying the remaining calls. Uncommissioned paragraphs cannot be reopened here.

We learned the joint distribution of each full strength score and whether its answer would match, overlap or miss the earlier quote. It has 16 score bins. For the primary copying policy, a correct outcome means the exact source and offsets selected by the original commissioned reader. It need not agree with the annotated answer. The Bellman comparison is exact under the fitted discrete conditional model. Independence of unobserved scores is a modeling assumption. A distinct decision rule targets expected source-supported answer F1 and gives an extra quarter point for locating the correct source.

## Frozen replay

All estimates use the same positions and answers where a check is purchased. The budget counts actual unpadded verifier inputs per question. Calls with a cached result are charged as if bought. Zero new reads means returning the estimate that was already available.

| Policy at 128 | Calls | Tokens | Address changes | Answer F1 | Source hit |
|---|---:|---:|---:|---:|---:|
| All commissions | 1.158 | 127.99 | 0% | 83.72 | 89.68 |
| Conditional last inspection only | 1.011 | 113.24 | 0.77% | 83.53 | 89.52 |
| Exact search for the copy objective | 0.994 | 111.69 | 0.85% | 83.55 | 89.58 |
| Overlap also earns credit | 0.984 | 111.10 | 1.00% | 83.51 | 89.61 |
| Predicted answer return | 0.989 | 111.12 | 4.18% | 83.18 | 89.52 |

Source is the [10,570-question SQuAD replay](../results/contest_replay_test.csv). The copying policy saved 12.73% of the planned verifier tokens, versus only 2.47% on [3,000 adversarial questions](../results/contest_replay_adv.csv). All the planned checks on the latter achieved only 23.64 F1. Agreement with a weak reader is an inadequate quality target.

## What did increasing resolution change?

At fixed price 0.15 per 128 tokens, merge adjacent strength bins of the fitted law. Recompute the decision after each purchased observation. This refines the modeled distribution of outcomes without changing which passages were originally available.

| Bins | Different inspection patterns vs 16 | Different returned addresses | Token change vs 16 | Answer F1 |
|---:|---:|---:|---:|---:|
| 1 | 1,024 | 306 | −125,777 | 82.81 |
| 2 | 795 | 182 | −90,340 | 83.17 |
| 4 | 318 | 26 | −16,338 | 83.49 |
| 8 | 255 | 14 | −6,341 | 83.55 |
| 16 | 0 | 0 | 0 | 83.55 |

The [raw results](../results/contest_replay_test_mesh.csv) include the additional widths and controls. The 16-bin model is the reference approximation. It is not a continuous ground truth. Most changes to computation at the finer settings left the returned span untouched.

## Did fewer tokens save wall time?

The [live test](../results/contest_live_test.csv) started each arm again from 10,000 question strings, including index cost. The difficult subset contains the 140 requests whose annotated source is among the eight candidates but falls below rank three in the inexpensive order. It is identified only for grading.

| Rule | Seconds | F1 | Source hit | Difficult F1 |
|---|---:|---:|---:|---:|
| Eight full checks | 280.91 | 83.41 | 88.27 | 42.69 |
| Original 128-token policy | 46.86 | 83.71 | 89.76 | 20.51 |
| Conditional inspection | 45.33 | 83.58 | 89.73 | 19.80 |
| Earlier adaptive rescan | 43.72 | 83.61 | 89.51 | 19.39 |

Conditional inspection was 6.20× faster than all eight calls but only **1.034× [1.020, 1.051]** versus the original 128-token method. Compared with the latter, 87 addresses changed and F1 fell by 0.13 points [−0.24, −0.02]. The [paired intervals](../results/contest_live_test_diff.csv) describe this run. They do not correct for choosing among 52 methods. The rescan also lacks a convincing gain on difficult questions.

Only nine of the 153 difficult cases in the full replay had their correct sources commissioned in the first place. A better cancellation rule cannot purchase an excluded passage. The [next test](REOPENING.md) restores all seven remaining options after reading the first one.
