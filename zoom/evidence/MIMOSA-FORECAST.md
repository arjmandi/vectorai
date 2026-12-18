# Of 391 quotations outside the list, which could a better ranker recover?

[Plan](../MIMOSA-CHOICE.md) · [Development choice](MIMOSA-CHOICE.md) · [Forecasts](../results/mimosa_test_forecast.csv) · [All models](../results/mimosa_test_probability.csv) · [Paired comparisons](../results/mimosa_probability_paired.csv)

**Only 14 of the 391.** On the 60 comparison books, the primary span reader put the correct phrase in its first 1,024 candidates for 1,409 of 1,800 questions. In 299 cases there was no literal target under the book's marking rule. In another 78 the target fell outside the five retrieved passages. Every remaining target fit in the 224-word limit. This breakdown uses the original scoring rule throughout. [A separate audit](YARROW.md) investigates punctuation and different sources.

The bottleneck inside the list is much larger. **976** included answers were below the first nonempty position. Even if a downstream selector got every question with a listed target right, it would still be limited to 78.28% on this *exact-span list* task. A quoted sentence can cover a target with a different surrounding interval. The list bound does not apply to all displays.

## Did the primary probability model help?

The model moves information between proposed endpoints through the words between them. The 16 models each scored 558,253,247 possible nonempty intervals in total. Extending labels during training admitted additional alignments. Evaluation still required the original words. The control column allows all 14 models without the transport term and reselects the best in each of 10,000 paired book resamples.

| Measure on all 1,800 | Primary | Best direct | Primary gain [95% interval] |
|---|---:|---:|---:|
| Log loss, lower is better | 3.738 | 3.210 | −0.528 [−0.641, −0.420] |
| Exact answer, decline allowed | 426 | 440 | −0.78 [−1.78, +0.11] |
| Best nonempty answer | 433 | 446 | −0.72 [−1.67, +0.11] |
| In first 16 | 1,033 | 1,055 | −1.22 [−2.28, −0.28] |
| In first 128 | 1,318 | 1,335 | −0.94 [−1.89, −0.22] |
| In first 1,024 | 1,409 | 1,414 | −0.28 [−0.61, −0.06] |

All gains except the first row are percentage points. The controls with the highest point estimates used an additive score for the first five rows and a scaled interior score for the last row. These are exploratory marginal intervals on familiar books.

## Why did more labels hurt log loss?

For transport, changing from literal to extended supervision reduced declines from 870 to 128 and increased correct first decisions from 327 to 426. Only 47 of the 128 declines had an empty target. The model assigned 3.07% mean probability to an empty target when the observed rate was 20.94%. The literal model assigned 23.31%. A system can improve its answer count and get worse at describing what it does not know.

The [display experiment](../MIMOSA-VIEWS.md) combines probability over many possible answers that support the same sentence. That decision has its own controls and its own score. None of the counts here establishes a win on semantic zoom.
