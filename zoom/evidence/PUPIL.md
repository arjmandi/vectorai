# Can a small reader answer a different question about the same evidence?

**Protecting unlikely counts improved agreement with the large reader by 3.22 points.** With the ordinary forecast, the protected reader scored 67.22 exact F1. The large reader scored 71.45. Using a quarter of the transformer arithmetic this way costs too much answer quality.

[Plan](../PUPIL.md) · [Fits](../PUPIL-LEARN.md) · [Locked comparisons](../PUPIL-TEST.md) · [Theory](../THEORY.md#553-what-to-keep-from-a-teacher-with-many-possible-answers) · [Reproduce](../REPRODUCE.md#fb-transfer-legal-answers-across-count-forecasts)

## What information is being transferred?

Suppose a reader expects one witness to an event. We can ask what evidence it would show **if there were at least three supporting quotations**. This changes the probabilities used to rank the quotations. It does not establish that three witnesses exist. Distinct quotations can refer to the same person. A display can also hide items below a threshold.

The [large reader](TALLY.md) assigns a probability to every legal set of nonoverlapping intervals. Partition these sets by the number of intervals, with the last class covering three or more. Within each class retain the expected start and end indicators and the entropy. They suffice to measure how well another reader predicts the entire distribution within the class. The training code uses source word locations because the two models sometimes split words differently. On 749 training questions at least one source word even changed which window owns its score.

We trained three otherwise identical readers on 14,116 questions. One learned from labels alone. The second also imitated the teacher in proportion to how likely the teacher thought each case was. The third gave half the weight of the conditional loss to whichever class the student currently reproduced least well. By the chain rule, the worst divergence over all changes in shared class probabilities equals the **largest** conditional divergence. This statement concerns the distributions of answers. It does not require the teacher's answer to be correct.

## Asking the hypothetical question

For each of 1,959 expanded MultiSpanQA public validation questions, impose each of the three positive count classes on both readers. Compare all names shown at price .35. Each reader must show at least one. Also check the source addresses.

| Training | Mean worst KL | Teacher-weighted KL | Same set of names | Same addresses |
|---|---:|---:|---:|---:|
| Labels alone | 4.295 | 0.940 | 2,201 / 5,877 | 2,018 |
| Teacher-weighted | 4.004 | 0.867 | 2,249 / 5,877 | 2,072 |
| Protect the worst class | **2.961** | **0.858** | **2,438 / 5,877** | **2,207** |

[All conditional costs](../results/pupil_fidelity.csv) are forward relative entropies in nats. The protected fit reduced the mean maximum by 1.043 [0.922, 1.170] relative to the teacher-weighted fit. Agreement rose from 38.27% to 41.48%, a gain of 3.22 points [1.89, 4.65]. The difference in teacher-weighted divergence, −0.009 [−0.035, 0.022], was inconclusive. The [simultaneous intervals](../results/pupil_effects.csv) use ten planned comparisons and 10,000 paired resamples of the 1,941 passage groups. They condition on these fitted weights and this public panel.

The [sufficient test for identical names](../THEORY.md#557-checking-a-whole-display-with-just-two-boundary-scores) certified 412 of the 2,438 agreements in the protected row. Across the three students and all three [display prices](../results/pupil_views.csv), it certified 3,333 of 20,087 agreements in 52,893 comparisons. No false certificate occurred. The test needs the divergence between both models. It is an audit of agreement, with no demonstrated saving at inference.

## Answering real questions

Now allow the reader to predict the count itself. Use its own setting selected on 1,574 reserved training questions. Each score is exact-match F1 for the central display. The multi-answer subset contains 653 questions. The unseen column covers the 1,691 questions whose source passages were absent from training.

| Method | All | Multi-answer | Unseen | Transformer work |
|---|---:|---:|---:|---:|
| Earlier small endpoint reader | 67.21 | 66.84 | 66.55 | 26.37% |
| Labels alone | 67.47 | 68.08 | 66.25 | 26.37% |
| Teacher-weighted | 67.59 | 66.34 | 66.92 | 26.37% |
| Protect the worst class | 67.22 | 66.43 | 66.16 | 26.37% |
| Large count reader | **71.45** | 70.20 | **70.70** | 100% |
| Released specialist | 55.15 | **74.90** | 52.54 | — |

The protected model's [gap](../results/pupil_effects.csv) against the large reader was −4.23 points [−6.37, −2.10], well outside the one-point target. Its gap against the released specialist on the multiple-answer questions was −8.47 [−12.48, −4.54]. No planned ordinary F1 comparison among the three new small models resolved a difference. The [specialist](DIAGONAL.md) has different training conditions. These results have no standing on a private leaderboard.

Decreasing the price for the protected fit twice [retained every name and address](../results/pupil_zoom.csv). It added 111 names, 52 correct, and then 190 more, 71 correct. This makes the distinction visible. A stable quotation can still be an irrelevant one.

[All settings and scores](../results/pupil_scores.csv) · [Arithmetic by depth](../results/pupil_cost.csv) · [CPU checks](../results/pupil_cpu_audit.csv) · [GPU checks](../results/pupil_gpu_audit.csv) · [Service timing protocol](../CLERK.md)
