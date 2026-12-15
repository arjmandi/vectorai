# Can an AI draw the field and solve its equation?

**Yes for a constrained family of equations.** A neural network predicted how valuable it would be to read each of 32 documents as other documents come into view. It emitted the whole curve in one pass. Across 10,901 questions drawing and integrating these fields was **10.8× faster than exact crossing** in the [matched rerun](../results/flip_test.csv). The exact solver itself is a later result. It improved on the original reference by 15.3× with identical final rankings. A subsequent [Fourier sweep](HARMONIC.md) reduced the matched neural advantage to **3.53×**. In the latest test an approximation using just two numerical points also beat the neural field on both time and mean price error. For retrieval, a simpler rule using only the initial probabilities was much faster and scored just as well on average.

[Plan](../BRUSH.md) · [Derivation](../THEORY.md#228-predict-a-bounded-field-once-and-evaluate-it-at-any-resolution) · [Parameters](../output/brush/methods.json) · [Predictions](../results/brush.csv) · [Paired uncertainty](../results/brush_diff.csv)

## 1. What information went into the equation?

Consider looking for an earlier forum post that answers a question. Give each candidate a chance $p_i$ of being the relevant one. Leave some mass for the possibility that the answer is elsewhere. The prior is learned from four inexpensive rankings, their agreement, position and input length. A separate frozen model supplies a 16-bin likelihood table describing how an expensive reader is likely to respond to relevant and background posts. None of the actual expensive responses enters the field before it is purchased.

Let $V(x)$ be the optimized expected discounted relevance if post $i$ is inspected independently with probability $x_i$. This assumes one marked location, potentially outside the list. Real relevance judgments can have multiple positives. We use the equation to **choose what to read**, then evaluate the resulting ordering using actual relevance judgments. Along a common purchasing probability $t$ the differential equation is

$$
\dot z_i(t)=\partial_i V(t\mathbf1),\qquad z_i(0)=0.
$$

The derivative is the value of inspecting $i$ now under a random pattern of rival inspections. Each final coordinate is its contribution averaged over random inspection orders. Their sum is $V(\mathbf1)-V(0)$. A nonzero contribution can arise from changing a rival's position even if the inspected post finishes low. Neither the equation nor the model contains the words of the post. To return text we follow a stored address. The time axis here is **progress in inspection**. A field for a book's actual word allowances is a different [construction](../THEORY.md#227-the-release-rates-solve-a-book-specific-gradient-flow).

## 2. What the model predicts

For each candidate the exact rate is a polynomial of degree at most 31. In a Bernstein basis its 32 coefficients lie between zero and $p_i$. Each coefficient is the expected value of an inspection given a particular number of rivals inspected. A network with **6,992 parameters**, stored in 30,030 bytes, consumes normalized weights, relative gaps and a projection of the sorted log weights. It predicts 32 bounded coefficients for each candidate. The same network applies to every candidate. A permutation permutes the results, ties receive equal rates, and scaling all in-list weights scales all outputs. We supervise the values of the curve and its integral. The latent coefficients need not be uniquely fitted.

The exact integral of the predicted curve is the arithmetic mean of its coefficients. Prefix sums give the intermediate solution at any time. This is how a single neural pass supports additional numerical resolutions. There is no visual estimation of arrow directions and no raster image to read back. The network has learned one observation law, list length and discount. Different probabilities still generate genuinely different equations. Other laws require separate testing.

**Training cost.** Three communities supplied 1,813 training rows and 431 validation rows. We added 2,048 synthetic laws to training. The [exact teacher](../results/brush_fit_labels.csv) took 33.15 seconds to label all four groups at 18 times. Both [training runs](../results/brush_fit.csv) of the primary model took 32.48 seconds combined, and all eight runs across four architectures took 104.58 seconds. These stages exclude development of the shared prior, document indexing, model startup and tuning. At these measured rates it takes about 9,250 questions to amortize the primary labeling and two fits against this exact calculation, or about 73,600 against the two-node alternative. These are linear projections assuming the same workload. There is no such break-even against the initial-probability rule on speed.

## 3. What changed on real retrieval tasks?

All methods used the same single wave, full set of 32 possible purchases, fee exponent 0.5, final scores and queue allowance of half the tokens of 16 full reviews. Only the priority input changed. Timing here begins with the prior vector and ends with integrated priorities. The separate [service comparison](../FORUM-SERVICE.md) pays for actual reading. The 10,901 questions belong to nine communities held out from fitting. Their earlier retrieval results were known when this follow-up was proposed.

| Priority | Seconds | Mean absolute integral error | Changed purchases¹ | Changed top results¹ | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Exact, 16 nodes | 77.688 | 0 | 0 | 0 | 35.582 |
| Two nodes | 10.032 | 0.000002 | 293 | 1 | 35.574 |
| Initial derivative | 0.436 | 0.000304 | 6,293 | 2,192 | 32.689 |
| **Neural field, degree 31** | **0.305** | **0.000071** | **2,609** | **83** | **35.637** |
| Neural field, degree 7 | 0.218 | 0.000067 | 2,499 | 76 | 35.576 |
| Direct integral network | 0.186 | 0.000082 | 2,817 | 191 | 35.372 |
| Single candidate network | 0.164 | 0.000429 | 6,953 | 241 | 35.634 |
| Initial probability times fitted constant | 0.00069 | 0.001729 | 7,323 | 243 | 35.646 |

¹ Counts of questions whose purchase set or final first post changed from the exact policy. Accuracy is macro-averaged over communities, numerical errors over coordinates. Time is summed over all questions. The first and last columns measure different things. Changes between two low-ranked candidates cost very little on this metric.

All three numerical targets passed. Mean error was below 0.001. Against the exact rule the paired difference in nDCG@10 was **+0.055 points** with a 95% interval of **−0.0025 to +0.110**, above the planned lower margin of −0.25. The measured priority speed ratio was **255.1×** with a community resampling interval of 234.1 to 282.5. A second [rotated timing](../results/brush_timings.csv) on 50 questions per community gave 252.5×. The ratio against two nodes was 32.9×. The intervals reflect 5,000 resampled sets of communities. Timing variability across devices or days is additional.

Against the direct network the field gained 0.265 points [0.148, 0.393] but used 1.64 times as long and 1,519 extra parameters. Against the initial probability, the difference was −0.009 points [−0.097, +0.071]. There is no evidence here of a useful accuracy advantage over that simpler policy. The direct and field networks have different output layers and supervision, so the first difference cannot be attributed entirely to the differential equation.

## 4. What changing resolution did

Keep the *same* neural network. Integrate with left endpoints on an equally spaced grid. With one step the ranking score was 32.76. With 2, 4, 8, 16, 32 and 64 steps it was 34.77, 35.37, 35.49, 35.58, 35.61 and 35.61. Mean absolute integration error against the **student's own solution** fell from 0.000283 to 0.000005. The exact mean of the coefficients removes this numerical error. The remaining error against the teacher is model error. In particular 64 steps changed 79 final winners versus 83 for the exact student integral. Resolution alone cannot guarantee a more accurate retrieval decision.

At 13 [additional times](../results/brush_field.csv) the mean derivative error was 0.000091 and the largest was 0.009696. The largest drift in the summed trajectory was 0.006822. On 1,024 unseen ordinary synthetic inputs, the maximum integrated error was 0.00610. Across 1,024 adverse inputs including extreme gaps and near ties, it rose to **0.05835**. The summed final gain was wrong by as much as **0.21578**. Symmetry and individual bounds do not enforce that sum. The neural approximation has no universal precision certificate.

## 5. Decision

Use this form when inspection values or their trajectories are themselves needed repeatedly. For the sole purpose of ranking forum results, the burden of proof is to beat the simple prior, and pay for the actual reader. A useful safeguard is to send uncertain priorities to a deterministic evaluator before they can change the purchase boundary. A separate test must distinguish the benefit of learning the entire curve from that of a larger output layer. The [original comparison](../results/brush_tasks.csv) remains fixed.

The architecture shares the motivation of [FastSHAP](https://arxiv.org/abs/2107.07436) and uses permutation structure associated with [Deep Sets](https://arxiv.org/abs/1703.06114). This experiment tests a particular analytic observation model, constrained neural field, and downstream policy. It supplies no priority claim for amortized attribution, no comparison to a trained image generator, and no lossless text compressor.

## 6. Size-matched follow-up

**Learning the curve improved the estimate even at identical parameter count.** The effect was much larger for the curve itself than for the ranking it controls. We paired 12 initializations and used exactly the same architecture, input arrays, optimizer, mini-batches and 120 epochs. Both networks predicted 32 numbers per candidate and used their mean as the integral. The control saw only integral targets. The field network saw integral and derivative targets. We used the first lowest validation integral error for both. The original winning network's parameters were reproduced with zero difference when checked at its original joint criterion.

| Error, millionths of a unit | Integral targets only | Also learned derivatives | Reduction | Paired fits improved |
|---|---:|---:|---:|---:|
| Integral on 1,024 new ordinary equations | 103.59 | 96.18 | 7.15% | 11 of 12 |
| Curve at 13 extra times on these equations | 604.93 | 131.75 | 78.22% | 12 of 12 |
| Integral on 10,901 forum equations | 72.01 | 69.03 | 4.14% | 10 of 12 |
| Curve at 13 extra times on these equations | 298.89 | 88.89 | 70.26% | 12 of 12 |
| Integral on 1,024 new difficult equations | 953 | 907 | about 5% | 8 of 12 |

These are mean absolute errors averaged over the 12 fits. On the [primary numerical comparison](../BRUSH-MATCH.md) the difference was 7.40 millionths, with a paired seed interval of 3.40 to 11.20. Both methods used approximately 0.238 seconds to generate the forum integral predictions. Total fitting times for the 12 copies were 188.53 and 165.33 seconds with and without derivative supervision, respectively. They use the same labels generated earlier. Each model takes 30,030 bytes. The mean advantage on the difficult integral test is inconclusive, with a seed interval from −81 to +147 millionths. The selected field model had a worst total-gain error of **0.259** there.

The macro nDCG@10 difference was **+0.067 points** over the same-size control. Resampling paired training seeds gave [0.033, 0.107]. Resampling whole communities at the average over fits gave [0.022, 0.113]. The validation-selected pair gave +0.058 [0.004, 0.123] across communities. Thus the planned comparison to an equal-size neural integral model passed. That is a small effect. Against the probability rule the selected field model was **−0.063** [−0.159, +0.023]. Its quality advantage over the cheapest heuristic remains unproven.

These resampling exercises condition on the other dimension. The two sets of 12 fits are paired, and the nine communities are the same in every fit. These data do not constitute 108 independent replications. Different model families and observation laws may behave differently.

[Original training data](../results/brush_fit_labels.csv) · [Paired fits](../results/brush_matched_fit.csv) · [New samples](../results/brush_matched_labels.csv) · [Held-out scores](../results/brush_matched.csv) · [Differences](../results/brush_matched_diff.csv)

## 7. A stronger exact reference

**The exact solver changed the comparison.** The original 255× ratio was measured against our 16-node method. We subsequently found a way to count the movements across each score threshold directly. Given the number of potential upward and downward movements, the next item in a random order either contributes its current discount or changes one of the counts. A small recurrence gives the exact integral over all orders. Two probability distributions and a reverse pass price each candidate. There is no numerical time grid in this solver. [Derivation and complexity](../THEORY.md#229-integrate-every-ranking-derivative-by-counting-crossings).

| Method on the same nine communities | Seconds in new run | Changed purchase sets | Changed ordered lists | Changed top results |
|---|---:|---:|---:|---:|
| Original exact integration | 77.611 | 0 | 0 | 0 |
| Two-node approximation | 10.266 | 293 | 280 | 1 |
| **Exact crossing counts** | **5.065** | **0** | **0** | **0** |
| Neural field, original weights | 0.469 | 2,609 | 2,407 | 83 |

The [matched experiment](../results/flip_test.csv) rotated order over communities. All solvers start with the same prior inputs and one thread. Model and module opening are [separate](../results/flip_setup.csv), with already compiled extensions. The lookup table is built within the exact operation. We verified all 116,673 paid observations and 15,714,126 input tokens through matching masks and token prices in replay. No new reader call is included here. The largest absolute deviation in the integrated values was $7.59\times10^{-16}$ and the largest discrepancy in total gain was $4.06\times10^{-15}$. All four [synthetic panels](../results/flip_test_tasks.csv) passed the numerical tolerance too.

The exact count method was **15.32×** [14.21, 16.49] faster than the original reference. It was even 2.03× faster than the two-node approximation. The neural field was **10.80×** [8.15, 16.35] faster than the improved exact reference. The second sample with 50 questions per community, four runs, and medians per task yielded 15.91× and 12.67×. These [intervals](../results/flip_test_diff.csv) resample communities. The original prediction itself ran in 0.305 seconds on the first timer and 0.469 seconds on the second. Use ratios within runs. Charging the original two primary fits and their label preparation would take approximately 156,000 questions to recover at the new speed difference, assuming equal batches. The crossing solver can compute integral labels directly. It does not generate all 18 separate derivative targets in that time.

**Limits.** The solver ran through 160 candidates in the [scale check](../results/flip_scale.csv) with 32.77 MB in the cubic table. At 160 it accelerated the integral by 23× but took 3.34 times as long for a single point. This is a solver for short candidate lists. The million-position result concerns a different equation. The application still has to justify paying for any priority computation beyond the cheap probability ranking.

[Design](../FLIPS.md) · [187 checks](../tests/test_flip_price.py) · [Implementation](../native/flip_price.cpp) · [Paired timings](../results/flip_test_timing.csv)
