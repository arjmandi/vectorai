# Can an enormous field be evaluated at the useful resolution?

**There is a large numerical effect.** On a synthetic field with 1,048,576 sites, one tested method cut 534 ms to 34 ms. It returned the model's completion probability and a sensitivity for every input. **There is a much smaller effect on ordinary book lists.** Computing the gradients on 1,379 real training questions took 119 ms against 228 ms for the uncompressed grid. A fixed coarse resolution met the same empirical error target on these lists in 106 ms. The faster arithmetic is useful for fitting a reader. The experiment makes no claim that an actual system reads a million pieces of text in 34 ms.

## 1. What the field means

Imagine that the answer requires passages A, B and C. A reader who finds A and B quickly can still run out of time before C. The score determines a rate for each passage. The gradient flow for the probability of still waiting for that passage is $H'_i=-r_i H_i$ with $H_i(0)=1$. Read in the order of the associated independent random arrival times. Each distractor consumes its actual number of words. The reader's patience, measured in words, has a specified exponential distribution. This is a training objective that values reaching the **last** required passage. No human patience curve was fitted.

The output $J$ is the probability of getting to all required evidence divided by the probability of having enough patience for the required words alone. The field gradient gives the effect of increasing any site's score on $\log J$. It can be used when the training annotation identifies the required set. The test reader has to choose an order without knowing that set. A forecast is still needed. The numerical guarantee covers neither the identity of the needed paragraphs nor what they say.

[Plan](../RACE.md) · [Large-field tests](../RACE-GRID.md) · [Challenge to numerical integration](../RACE-MOMENTS.md) · [Derivations and proofs](../THEORY.md#127-train-on-the-time-until-the-last-required-passage)

## 2. Four ways to calculate the same output

1. **Small exact problem.** A distractor of length $c$ independently blocks the answer with probability $1-e^{-c/b}$, where $b$ is mean patience. The chance of no blocker before the last required arrival is exactly $J$. Average over sets of blockers and solve a positive recursion. We can do this for seven distractors. At 512 addresses, enumeration is prohibitive.
2. **Full numerical grid.** Condition on the last required arrival time. Sum over which of the required clocks arrived last. Every other site now contributes a factor. We integrate over one log-time axis, never a Cartesian grid of a million dimensions. The spacing proof controls relative error even for rare joint events. The number of required sites affects spacing. The number of distractors affects where the integral has to begin and end.
3. **Early end and shared coefficients.** A sufficient mass of conflicting early arrivals bounds the remaining tail. At early times many low-rate sites contribute small changes. Collect their first few powers once, reuse them across grid points, then distribute the gradient back to the original sites. Use the exact rates for the rest. The algebra preserves a requested error limit. More sites can make sharing easier.
4. **Skip the grid if possible.** A second bound checks whether moments of the total blocking rate already determine the result to the desired precision. If it passes, differentiate a small recurrence. Otherwise return to the shared field. This saves grid points, yet the preliminary work can take longer. A separate direct competitor always substitutes the mean blocking rate. That one gives a lower bound and has no requested error control.

The [spacing proof](../THEORY.md#128-a-relative-accuracy-guarantee-for-large-reading-fields), [early end](../THEORY.md#129-stop-the-integral-when-the-unseen-distractors-are-enough), [shared adjoint](../THEORY.md#130-share-moments-over-the-low-rate-part-of-the-field) and [grid-free alternative](../THEORY.md#131-a-test-for-skipping-the-numerical-field-altogether) are in real arithmetic. The tests below check the actual implementation, including its initial failures.

## 3. Where the gain is large

The following test uses independent standard normal log rates, three required addresses and integer costs uniformly sampled from 10 through 299. Mean patience is 512 words. Tolerance $10^{-6}$ applies to relative probability error **and** the maximum absolute error in any log-gradient coordinate. Times include conversion inside the numerical routine, the call and full output. They exclude feature extraction, network evaluation, constructing the inputs and compiling the native kernels. The main synthetic example is one field, each method run seven times in randomized order on a shared Apple M1 Pro. The table gives medians. Other experiments ran concurrently.

| Evaluation on 1,048,576 sites | Grid points | Time | Passed this case |
|---|---:|---:|---|
| Full integral | 76 | 534.1 ms | Yes |
| Stop at the tail bound | 33 | 231.6 ms | Yes |
| Share over all 33 retained points | 33 | 34.0 ms | Yes |
| Certified moments, degree 3 | 0 | 43.1 ms | Yes |
| Always take the mean | 0 | 32.2 ms | No |
| Always take degree 2 | 0 | 39.8 ms | Yes |
| Shared coefficients with a fixed spacing of 0.25 | 43 | 33.0 ms | Yes |

The measured 15.7× ratio uses full quadrature. Sharing alone gives 6.8× over the stopped grid. Giving a tuned fixed spacing the identical sharing mechanism removes this large gap. The observed speed of 26–40 ms for the shared method across seven million-site configurations includes ties, rare successes, a few very fast distractors and an uneven rate distribution. The test contains one independent field per configuration at this size. No population speed interval is inferred. All four controlled algorithms passed 324 combinations of field and tolerance against the stricter numerical reference. For these measurements the arrays of scores, word costs and returned derivatives alone occupy about 20 MiB per million-site problem.

[Synthetic inputs and clock](../experiments/race_clock.py) · [All measured times, degrees and failures](../results/race_clock_stress.csv)

## 4. What changes on a real book?

We used the 16 training novels and four-fold out-of-book predictions. Of 1,633 uniquely aligned training questions, 1,379 had every required site inside the 512 candidates. The timing study needs known intact targets. Retrieval experiments retain proposal failures. Weights came from the cheap fragment ranker with the 1,024-word price. One evaluation covers all 1,379 questions. Timings sum medians of three trials per book. Ratios compare full to shared, with 5,000 resamples of the 16 titles.

| Requested tolerance | Full | Shared | Full / shared, paired 95% | Moment test with fallback | Grids avoided |
|---|---:|---:|---:|---:|---:|
| $10^{-3}$ | 137 ms | 89 ms | 1.53× [1.50, 1.58] | 109 ms | 297 |
| $10^{-6}$ | 228 ms | 119 ms | 1.91× [1.84, 1.98] | 141 ms | 271 |
| $10^{-9}$ | 344 ms | 154 ms | 2.24× [2.17, 2.31] | 174 ms | 241 |

At $10^{-6}$ the additional test skipped 19.65% of grids and **slowed** execution by 18.4%. This is an example of a successful decision rule with a poor overall implementation cost. The simple mean took 23 ms and missed the limit on 1,291 cases. A fixed shared spacing of 0.4 worked in 106 ms at this precision but failed 946 times at $10^{-9}$. Spacing 0.25 passed the tighter tolerance in 162 ms. We used the shared calculation in full-list training.

[Title timings](../results/race_clock_shelf.csv) · [Paired comparisons](../results/race_clock_summary.csv) · [Training plan](../RACE-CALIBRATION.md)

## 5. How reliable are the numbers?

The [independent reference code](../experiments/race_precision.py) uses 160-digit inclusion-exclusion on 16 small cases, adaptive Gauss-Kronrod quadrature on 64 real instances, and an 85-digit binomial mixture on six equal-rate populations. For a common ratio $r$ of negative to positive rates, conditional on exactly $k$ blockers, completion has probability $\prod_{i=1}^m i/(i+rk)$. Differentiate this identity and distribute the result by symmetry. A binomial truncation beyond $\sqrt{130n}$ from its mean leaves tail mass at most $2e^{-260}$. The largest examples include a normalized success probability near $1.9\times10^{-42}$.

Three controlled methods at four precisions exercised 1,032 comparisons. Slow addition errors in the first version caused six failures at the most stringent setting. The repair uses compensated accumulation and, for long tight computations, a log product that keeps small changes. On repeating the checks all 1,032 passed. At $10^{-11}$ the maximum relative probability error in the equal-rate groups was $2.15\times10^{-13}$ or smaller. One of the 64 numerical reference calls reported a convergence warning. A separate split integral with a different rule converged and confirmed the result. The full timings above use the corrected code. Fixed spacing trials and unchecked moment orders are excluded from the controlled count and remain in the tables.

[Before](../results/race_precision_initial.csv) · [After](../results/race_precision.csv) · [Reference recheck](../results/race_precision_reference.csv) · [Status and maxima](../results/race_precision_summary.csv) · [Correction history](../CLARIFICATIONS.md)
