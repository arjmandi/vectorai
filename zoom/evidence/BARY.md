# Can solving the equation more accurately lose information?

[Design](../BARY.md) · [Proof](../THEORY.md#622-retain-mass-and-first-moment-in-a-single-coefficient) · [Numerical plan](../BARY-CHECK.md) · [Integration table](../results/bary_integration.csv) · [Implementation check](../results/bary_precision.csv)

Yes, for a specific statistic we want the memory to preserve. Suppose we keep a small subset of a book's words. On a bank of example queries the omitted words used to carry some fraction of the attention and to contribute a weighted sum of values. We want the smaller memory to retain both totals when summed across the examples. The first step of a gradient equation does exactly that in exact arithmetic. Tracking that equation more accurately up to the same time leaves a gap.

## Two errors moved in opposite directions

We used 16 groups of four synthetic heads, three levels of score variation and three ways of weighting probes. The same 576 weighted instances were tested at every resolution. Each row gives the mean of per-instance relative errors. The starting value is 100% in each column.

| Steps to reach time one | Distance from continuous solution | Remaining mismatch in the two totals |
|---:|---:|---:|
| 1 | 54.302% | Below 0.000001% |
| 2 | 17.662% | 25.000% |
| 4 | 7.740% | 31.641% |
| 8 | 3.655% | 34.361% |
| 16 | 1.779% | 35.607% |
| 32 | 0.878% | 36.206% |
| 64 | 0.436% | 36.499% |
| Exact at time one | 0% | 36.788% |

**Why this happens.** The equation says that the total mismatch decays at a rate equal to its current size. One straight step of length one takes that mismatch to zero. A sequence of smaller steps keeps updating the rate. The true trajectory has only removed about 63% of the mismatch by time one. The maximum absolute deviation of the measured residual vector from the predicted one, relative to its starting norm, was $2.25\times10^{-15}$ or less. Two independent computations of the first correction agreed to within $9.35\times10^{-14}$ per coordinate after dividing by one plus the magnitude of the direct result.

This is a test of time discretization. Changing the retained positions, changing the example queries and running longer are different interventions. There is also a simple way to get the first step without integrating at all, by directly redistributing the omitted contributions. It is an essential comparison.

## Can we keep the messages in their original range?

We compared 3,456 constrained head fits with a separate double-precision implementation. They included sixteen full steps as well as a single step and four steps, with and without derivative measurements. In this experiment more steps also mean more time. The 32-bit implementation used batched operations on the CPU. Every coordinate stayed within the original range, every mass was at least one, all results were finite, and every final double-precision objective was at most its starting value.

| Score standard deviation | Maximum error in a stored value before rounding | Maximum error in log mass |
|---:|---:|---:|
| 0.5 | 0.00001309 | 0.00001012 |
| 2 | 0.00001870 | 0.00000760 |
| 5 | 0.00015307 | 0.00006215 |

## Why a better fit can still give a worse answer

Keep a word valued at +1 and discard one valued at −1. A calibration question gives those words 20% and 80% of its attention. One step exactly reproduces its answer of −0.6. A new question gives the same words 95% and 5%. Its true answer is +0.9. The one-word memory previously returned +1 and now returns −0.6. The calibration loss became zero and the sign of the answer became wrong.

These calculations check a specific part of the text-to-memory pipeline. Aggregate conservation says nothing by itself about the accuracy of new questions, and the continuous solution here is unconstrained. Later projected steps satisfy a loss bound but can give up exact conservation.

## Can we preserve the totals at every step?

**Yes.** Begin with the direct redistribution and spend later steps on differences among example queries. Subtract the average part of the change, then constrain each channel to its admissible range while matching its total. The [derivation](../THEORY.md#626-remove-the-common-error-before-integrating-the-remaining-field) gives a finite bound on the loss for a fixed choice of ranges. It applies at every intermediate update. The weights and messages can be fitted without introducing any further coordinates into the stored memory.

We tested 192 fresh synthetic heads with 128 calibration queries and 128 independent queries per head. These were random attention scores, with no meaningful relationship between the queries. The [new plan](../BARY-REFINE.md), [individual results](../results/bary_refine_cases.csv) and [totals](../results/bary_refine.csv) keep the distinction between fit and prediction visible. All methods begin at the same first step. We compare them after a total of 16 steps of length one.

| Constraint | Calibration loss remaining | Largest drift in totals | Invalid masses | New-query error |
|---|---:|---:|---:|---:|
| Initial redistribution alone | 100.00% | 0% | 0 | **0.41191** |
| No constraint | 95.83% | Below 0.000001% | 21 | 5.12397 on valid rows |
| Range only | 96.02% | 21.17% | 0 | 0.42837 |
| Keep all masses fixed | 99.66% | Below 0.000001% | 0 | 0.44026 |
| Fixed floor for each mass | 96.58% | Below 0.000001% | 0 | 0.42477 |
| Update floors after each step | 96.21% | Below 0.000001% | 0 | 0.43083 |

Calibration loss is the mean of per-head ratios. Drift is the joint norm of the change in weighted totals divided by the total mass added, maximized across heads. Error is pooled root mean squared error in the original value units. For the unconstrained method, 31 of 24,576 new queries had a nonpositive denominator and were excluded from its error. A nonpositive mass also disqualifies a reader that uses log weights. The three conservation schemes had no range failures, no invalid masses and maximum drift below $10^{-14}$ at every recorded step.

The method with a moving floor kept about 95% of the calibration improvement of the range-only method. All refinements were worse on new queries than the first step. This is a useful stress test of overfitting. A real language model can have predictable relationships between the stored and future queries, unlike this random control. The separate [language pilot](../BARY-TRIAL.md) includes the one-step redistribution.
