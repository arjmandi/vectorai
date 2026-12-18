# Can a reader use what it thought at earlier widths?

[Predeclared interventions](../BALSAM.md) · [Frozen choices](../results/balsam_picks.csv) · [Paired comparisons](../results/balsam_paired.csv) · [Gains and losses](../results/balsam_cross.csv) · [All 87 pairs of fits](../results/balsam_settings.csv)

**Earlier responses helped most at 224 words. The reader chosen on development also dropped an entire class of answers.** The 36 matched direct history fits each got more complete question groups right at 224 words than their current-only refits. With the strongest member of each set selected again in every paired passage draw, the difference at that level was +1.07 points [0.10, 2.33]. That comparison did not clear the confidence threshold at 48 or 112 words. The single history model selected on development did not clear it at any width.

## What does history add?

Each fitted model sees its own question-only scores, the latest scores, and the responses to the first and most recent earlier nonempty views. Unchanged views use the same observation once. An answer to another version never enters the decision. Retaining earlier responses costs work if the user requests only the longest view. The experiment measures quality.

We reproduced all 87 pairs of original settings and their decisions. For each history fit, we also changed **only its available features**, first hiding every earlier observation and then retaining only the most recent distinct one. Removing observations from a frozen fit can hurt because its inputs changed. A separate comparison trains a new model from scratch without those inputs. The 36 direct pairs include ordinary and shuffled controls.

[Input counts](../results/balsam_inputs.csv) show 6,959 of 7,240 requests had at least one earlier distinct nonempty view by 112 words. The same number had an earlier view by 224. Only 3,670 had two. At 48 words no history intervention can change the input. All 87 pairs of observed and hidden-history predictions agreed there. Retraining can still change this first decision.

| Complete groups out of 2,057 | 48 | 112 | 224 |
|---|---:|---:|---:|
| History rule chosen on development | 524 | 594 | 596 |
| Same model, earlier responses removed | 524 | 589 | 577 |
| Same model, most recent earlier response retained | 524 | 594 | 587 |
| Paired current-only refit | 535 | 582 | 579 |
| Current-only rule chosen independently on development | 538 | 595 | 586 |
| Best of 36 direct history fits at this width | 551 | 609 | 608 |
| Best of 36 direct current-only fits at this width | 550 | 595 | 586 |

At 224 words the selected history model gained 101 complete groups and lost 82 compared with hiding the history, a difference of +0.92 points [−0.34, 2.18]. It was ahead of its refit by +0.83 [−0.39, 2.05] and ahead of the independently selected rule by +0.49 [−0.73, 1.70]. Against the two sets of 36 the differences from short to long were +0.05 [−0.63, 0.68], +0.68 [−0.39, 1.85] and +1.07 [0.10, 2.33]. Their mean was +0.60 [−0.07, 1.35]. This restricted comparison does not supersede [the wider 938-control test](HIBISCUS.md).

Across 87 matched refits, history won 25 times at 48, 74 at 112 and 85 at 224. Among the 36 direct settings the corresponding counts were 9, 34 and 36. These models are dependent. Treat these counts as descriptions of the menu. The two retrospectively selected leaders gained 1.31 points at 112 and 1.94 points at 224 over their own refits. Their identities were already known before this diagnostic.

## A class of errors more history did not fix

The selected history fit gave **3,488 yes, 3,752 no and zero unknown** answers at 224 words in the [original decision table](../results/hibiscus_archive_summary.csv). Its development-selected current-only competitor also gave zero unknown. The two retrospective leaders gave 137 and 148. There is no structural requirement to drop the class.

| Human change requiring a different answer | Pairs | Correct direction | Both answers right |
|---|---:|---:|---:|
| Yes to no | 451 | 336 | 132 |
| No to yes | 487 | 377 | 157 |
| Yes or no to unknown | 101 | 77 | 0 |
| Unknown to yes or no | 56 | 46 | 0 |
| Outside the available vocabulary | 12 | 0 eligible | 0 |
| Total | 1,107 | 836 | 289 |

The [direction test](EDELWEISS.md) says a shared preference chosen with the labels could separate 123 of the 157 supported changes involving unknown. A single global adjustment need not work on all of them. The 289 complete pairs fall short of the 296 with all previous scores removed. Even an improvement on complete groups can conceal a regression on edits.

[Reference transitions](../results/balsam_transitions.csv) · [Paired change in feasibility](../results/balsam_effects.csv) · [Anonymous passage counts](../results/balsam_passages.npz)

Exploratory analysis on the same 700 passages with 10,000 paired draws. All 7,240 requests, 1,402 complete quartets and 1,107 scope changes remain in the tables. These are pointwise 95% intervals. There is no simultaneous three-width success and no independent benchmark claim. The earlier batch shape issue remains in these stored scores.
