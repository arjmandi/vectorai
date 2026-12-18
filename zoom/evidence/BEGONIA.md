# Can we tell which yes or no answers to withhold?

[Question and locked choices](../BEGONIA.md) · [Decision rule and proof](../THEORY.md#1010-withholding-a-particular-yes-or-no) · [Development selection](../results/begonia_picks.csv) · [All test decisions by policy](../results/begonia_summary.csv)

**Only a small fraction of the missing answers were recovered.** The previous [history reader](BALSAM.md) never answered “don’t know.” At 224 words the new rule made that choice 153 times, restoring 40 of 431 unknown answers while displacing 75 correct yes/no answers. It completed four more groups and broke 17. The damage came from overriding answers the passage had actually settled.

| Words | Unknown correct / issued | Right binary answers lost | Complete groups gained / lost | Groups correct out of 2,057 | Best control | Difference in points [paired 95%] |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 36 / 131 | 55 | 5 / 16 | 513 | 564 | −2.48 [−3.94, −1.91] |
| 112 | 38 / 156 | 77 | 4 / 19 | 579 | 615 | −1.75 [−3.25, −1.12] |
| 224 | 40 / 153 | 75 | 4 / 17 | 583 | 614 | −1.51 [−2.96, −0.97] |

Gains and losses are against the unmodified history reader. The final column compares the frozen choice against 1,523 earlier policies plus 544 new direct controls, reselecting at each width on every one of 10,000 paired draws of 700 passages. The mean difference was −1.91 [−3.12, −1.57]. Simultaneous lower limits for the three widths and the mean were −4.25, −3.58, −3.30 and −3.33. Including every other policy, even alternative fits of the proposed method, gave the same point estimates. All 7,240 decisions, 89 unsupported references, 2,057 groups and 1,402 complete quartets remain in the comparison. These repeated experiments on supplied passages are exploratory.

## Where the losses arise

At 224 words the selected model completed **one of 157** required scope changes involving unknown. It also lost ten of the 938 binary changes relative to the original. These changes, plus 12 outside the answer set, gave 280 of 1,107 fully correct pairs. The change across all 1,107 pairs was −0.81 points [−1.44, −0.27]. Finishing an answer pair requires both decisions. The benefit of restoring an unknown is wasted when the other answer remains wrong.

A model trained on the actual groups gained +0.11 points [−0.18, 0.42] in mean complete groups over the same ordinary pair losses, and +0.15 [−0.13, 0.42] over shuffled groups. These intervals include zero. Conditioning the override on which answer was offered did not solve the semantic problem.

## Where the comparison got stronger

The 112 and 224 leaders both used ordinary three-way training on the richest features with a freely selected threshold. They used **different** binary offers from a retrospective analysis of [the global thresholds](CALENDULA.md). This raised 611 to 615 and 611 to 614, respectively. Neither is a validated replacement for the selected method. Excluding retrospective offers, the best new counts were 544, 604 and 601, all below the previous controls.

Training used only the original 5,832 requests with 5,724 supported targets. The 42 fitted heads used final scores, depth trajectories or those trajectories plus seven small-reader prompts, earlier views and visible text cues. The separate binary offers were generated out of fold on development. We froze 720 combinations of head, offer and threshold before grading and included 16 additional binary controls. Development chose the 36-depth grouped loss with ridge 0.01 and the 10% recovery constraint. On those 1,110 requests it recovered 16 of 144 unknown decisions across three levels at 62 overrides. The test did not require the same number of overrides.

| Maximum separate reader inputs to reach each view | 48 | 112 | 224 |
|---|---:|---:|---:|
| Selected history rule with override | 6 | 9 | 12 |
| Same binary offer alone | 6 | 9 | 12 |
| Rich retrospective leaders | 20 | 30 | 40 |

These are upper counts for distinct views including the blank observation. Readers differ in size. The selected rule uses the same Qwen scores as the offer plus a fitted map. Its offer also reads with two adapted models. The rich rules add seven separate prompts per distinct view. The [input inventory](../results/begonia_inputs.csv) records 25,109 large-reader inputs and 175,763 small-reader prompts across the held requests, with original component times. These reuse measurements exclude serving overhead and are unsuitable for a wall-clock savings claim.

[Recovery and damage](../results/begonia_details.csv) · [Read costs](../results/begonia_prices.csv) · [Paired contrasts](../results/begonia_paired.csv) · [Anonymous passage counts](../results/begonia_passages.npz) · [Replication](../REPRODUCE.md)
