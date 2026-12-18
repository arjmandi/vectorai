# Did training on complete negation edits preserve meaning?

[Question](../MYRTLE.md) · [Loss and proof](../THEORY.md#973-a-differentiable-training-objective-for-complete-edit-groups) · [Training](../MYRTLE-FIT.md) · [Test fixed before reading](../MYRTLE-CHECK.md) · [Previous larger reader](DAISY.md)

**Training related edits together made this reader more sensitive to changes in scope. It also made it more likely to change a correct answer when the meaning stayed the same.** Ordinary training kept 336 groups correct at every zoom level. The joint loss kept 292, a difference of −2.14 percentage points [−3.66, −0.63] over 2,057 groups. The development result did not carry over.

## Same passage, one version at a time

Use the [CondaQA](https://aclanthology.org/2022.emnlp-main.598/) passages supplied for this test. Each question must survive all its available edits. Protect the same source sentences as in [BLUEBELL](BLUEBELL.md). At 224 words every passage fits. Evaluation sees one request at a time without its edit label, other versions, or their answers. Keep all 7,240 requests, including 89 with a response outside the yes, no and unknown vocabulary. Count those as errors.

| Words | Joint correct answers | Joint complete groups | Ordinary complete groups | Best competing groups | Joint minus best in points, 95% interval |
|---:|---:|---:|---:|---:|---:|
| Question alone | 3,291 | 153 | 162 | 163 | −0.49 [−1.99, −0.05] |
| 48 | 4,101 | 449 | 480 | 492 | −2.09 [−4.35, −0.53] |
| 112 | 4,115 | 450 | 491 | 517 | −3.26 [−5.66, −1.60] |
| 224 | 4,130 | 472 | 470 | 531 | −2.87 [−5.16, −0.92] |
| All three nonempty screens correct | 3,318 | 292 | 336 | 336 | −2.14 [−3.85, −0.92] |

The joint model averaged 22.22% complete groups versus 23.35% with ordinary training (−1.13 [−2.66, 0.39]) and 24.96% for the reselected best (−2.74 [−4.72, −1.35]). Its worst width lost 3.26 points [−5.73, −1.89]. Of 1,402 complete four-version groups, 161 stayed entirely right through zoom versus 168 with ordinary training. At least one earlier correct answer was lost on 843 requests versus 725. Use 10,000 paired draws of 700 passages with every edit and screen kept together. For the best competitor, reselect among 458 previous policies plus the three other current readers at each width in every draw. They include much more expensive readings. This is an exploratory quality test.

## Why extra changes were insufficient

At full context, compare the original question with the version in which the scope of a negation changed.

| Condition | Pairs | Ordinary changed | Joint changed | Ordinary both correct | Joint both correct |
|---|---:|---:|---:|---:|---:|
| Change required | 1,107 | 312 | 387 | 222 | 236 |
| Stability required | 461 | 51 | 87 | 265 | 243 |

Of the 75 additional changes in the first row on balance, 14 were additional pairs answered correctly and 61 were additional changes with at least one error. The second row lost 22 correct pairs. Overall, 479 correct pairs versus 487. A similar tension appeared for affirmative edits. Fully correct pairs requiring a switch increased from 357 to 370, but stable pairs fell from 163 to 158. On meaning-preserving paraphrases the joint model flipped 260 times versus 222, out of 1,823.

## Check the competing explanations

The same [multilingual inference model](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) received 1,108,227 trainable parameters per run. All three used the same six-epoch schedule and [5,724 supported labels](../MYRTLE-COUNTS.md) from 5,832 training requests per epoch. Choose the checkpoint on 1,110 development requests. Joint epoch six scored 268 of 984 group-by-width decisions versus 247 for ordinary epoch one, giving up 51 individual answers in the process. The regrouped control selected epoch five and answered yes on all test inputs. This collapse prevents attributing the entire advantage over the regrouped control to meaningful grouping. The ordinary reader returned zero unknowns at 224, compared with 518 for the joint model. These are different response distributions.

Every reader reproduced its original output digest in a new process on 25,109 distinct token sequences. [Early numerical failures](../MYRTLE-STABILITY.md) and [the deterministic gradient repair](../MYRTLE-PULLBACK.md) are retained. Changing right padding on 512 sequences changed one decision each for the ordinary and joint models, with prior margins about 0.00063 and 0.00473. Keep the original shapes. These are repeatability checks at the specified shapes, not a proof of arithmetic invariance.

A better training target would distinguish two different errors. The model can misunderstand the predicate, or it can fail to recognize which fact changed. Test future combinations against a direct ensemble given every logit and a rule that simply keeps the early answer. Never use another edited version as a test-time hint.

[Individual and group outcomes](../results/myrtle_summary.csv) · [Edit pairs](../results/myrtle_changes.csv) · [Paired comparisons](../results/myrtle_paired.csv) · [Aggregate passage counts](../results/myrtle_passages.npz) · [Replay](../experiments/myrtle_grade.py)
