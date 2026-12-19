# Can we stop refining before all the numbers are known?

**Yes for the numerical decision. Six coordinates per position certified the exact choice of words on 3,065 of 3,072 questions. The resulting reader still missed the target for actual answers.** At the 40% cut, even exact decoding lost 2.946 F1 points against eight reads. The allowed loss was one.

[Study plan](../DICE.md) · [Numerical details](../DICE-NUMERIC.md) · [Why change the first words?](HALO.md) · [Proofs](../THEORY.md#688-choosing-a-phrase-by-expected-overlap) · [Rebuild](../REPRODUCE.md#hm-check-the-best-possible-overlap-under-the-locator)

## A concrete version of resolution

A locator gives a start score and an end score to every position. Consider every quotation up to 30 positions long. Pick a quotation that maximizes expected overlap with an answer drawn from the locator's own distribution. Two names sharing a last name at the same location get partial credit. Two occurrences of the same words at different positions need not. A human answer is graded separately by normalized word overlap.

At each position write down the mass of intervals of each possible length that cover it. With 30 possible lengths this takes 30 numbers per position. A differential equation determines how to combine them for any proposed answer length. The equation's limiting solution has a cheap approximation with a selectable number of columns. Store each position's contributions to just those columns. We can then compute upper and lower bounds on the score of **every** possible answer. When one lower bound exceeds all competing upper bounds, no further refinement can change the choice.

We compared this calculation with a same-width interpolation of the exact response at selected lengths. We used the same first column for both. [The derivation](../THEORY.md#689-a-low-rank-solution-and-a-stopping-certificate) uses a standard low-rank method and checks its **actual integer coefficients**. The direct answer is the exact maximizer under a distribution discretized with 33,554,432 units of mass. With the primary settings the mean measured total variation introduced was 0.00000752 and the maximum was 0.0000552. The certificate is conditional on that distribution.

## What changes with precision?

At the primary strength of one, the 3,072 opening paragraphs contain 477,504 tokens. There are 12,988,812 possible returns. Every exact maximizer was unique. The entries count questions. A matching answer can be correct even when the bounds are too loose to prove it.

| Coordinates | Field matches | Field proofs | Balanced interpolation matches | Interpolation proofs |
|---:|---:|---:|---:|---:|
| 1 | 2,311 | 51 | 2,311 | 51 |
| 2 | 2,750 | 351 | 2,148 | 260 |
| 3 | 3,008 | 2,102 | 2,297 | 328 |
| 4 | 3,062 | 2,901 | 2,497 | 439 |
| **6** | **3,071** | **3,065** | 2,862 | 1,770 |
| 8 | 3,071 | 3,068 | 2,935 | 2,144 |
| 12 | 3,071 | 3,068 | 3,017 | 2,632 |

The six-coordinate field certified **99.77%**, clearing the 95% numerical target. Of seven unproved proposals, six were right. The seventh required a correction. Increasing to twelve coordinates still left one mistake in the unchecked proposals. At score strengths one half and two, six coordinates certified 3,041 and 3,071. Across all widths and strengths there were zero incorrect certificates. Every published refinement chain with exact fallback recovered every exact action.

[Input accounting](../results/dice_trial.csv) · [All widths](../results/dice_time.csv) · [Refinement and second looks](../results/dice_adaptive.csv)

## Was the calculation economical?

| Procedure after receiving the same integer probabilities | Passed on the first attempt | Full exact fallback | Time |
|---|---:|---:|---:|
| Exact common denominator | 3,072 | — | 284.32 ms |
| Direct rounded coefficients, certify or fall back | 3,072 | 0 | 219.37 ms |
| Three coordinates, then six, then exact | 2,102 | 7 | 100.46 ms |
| Four coordinates, then exact | 2,901 | 171 | 91.71 ms |
| **Six coordinates, then exact** | **3,065** | **7** | **81.92 ms** |

The six-coordinate calculation, including fallback, was **2.68×** as fast as the direct procedure with its own proof. Adding the measured 58.73 ms to form the shared probabilities gives **1.98×**. Both omit the initial network, setup of the shared length maps, the choice to open, late paragraph readings and returned text. This timing is a CPU computation on familiar inputs, with three repeats and a concurrent story experiment. It does not show a twofold saving in the complete question-answering service.

The six-coordinate prefix table occupied 23.07 MB, versus 115.34 MB for all 30 coordinates. The input probability array itself took 57.30 MB and the original compact head scores only **2.87 MB**. The comparison reduces one intermediate representation. A completed answer to a single fixed request would take much less storage still. A new question usually changes the underlying distribution. These distinctions matter for the goal of a reusable book representation.

## Did the words improve?

Keep the same questions and paragraphs chosen for the [three-strength opening test](HALO.md). On the chosen share replace the first quotation with the full exact expected-overlap winner. On the other questions retain all eight readings as before. The exhaustive answer scores 84.944 F1 on this sample.

| Share handled by the locator | Original F1 | New F1 | Change | New loss against full |
|---|---:|---:|---:|---:|
| 10% | 84.721 | 84.721 | 0.000 | 0.223 |
| 25% | 84.099 | 84.118 | +0.020 | 0.826 |
| **40%** | **81.973** | **81.998** | **+0.025** | **2.946** |
| 50% | 80.188 | 80.190 | +0.001 | 4.754 |
| All | 63.168 | 62.419 | −0.749 | 22.525 |

Of 1,228 proposals left to the locator at 40%, the new action changed 34. Ten improved and nine declined. The change was +0.025 [−0.060, +0.111] F1 points. The difference from the full reader was −2.946 [−3.601, −2.308]. These are paired descriptive 95% intervals from 10,000 article resamples of the frozen choices. Opening all possible **phrases** at an address cannot supply information the prediction did not capture.

At this same cut the exact actions at strengths one half and two scored 79.716 and 81.962. Changing the strength changes the underlying estimate of truth. Changing the number of columns changes only the accuracy of the solver. At three columns and unit strength the field led balanced interpolation by 0.336 [0.209, 0.482] points. At six columns the difference was 0.031 [−0.005, +0.076]. Improvement against an approximate algorithm need not imply improvement against the original answer.

[All quality outcomes](../results/dice_quality.csv) · [Intervals](../results/dice_changes.csv) · [Paired article sums](../results/dice_articles.csv.gz)

## Stress test with a known answer

Give two well-separated phrases additional mass over a regular background. When their weights differ by a factor of two, the stronger phrase is easy to identify. Make them differ by one unit out of about 33.55 million. The same phrase still wins, but proving it is harder. An independent [analytic argument](../THEORY.md#690-a-separated-pair-of-long-record-maxima) establishes both optima at every tested size.

| Positions | Allowed length | Field at six, easy | Direct, easy | Field at six, one unit | Direct, one unit |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 30 | 0.74 ms | 1.88 ms | 0.73 ms | 1.83 ms |
| 65,536 | 30 | 11.42 ms | 30.83 ms | 11.42 ms | 30.83 ms |
| 1,048,576 | 30 | 190.16 ms | 542.32 ms | 192.33 ms | 526.94 ms |
| 65,536 | 128 | 47.09 ms | 475.65 ms | 46.68 ms | 479.27 ms |
| 65,536 | 512 | 188.89 ms | 7,031.42 ms | 181.01 ms | 6,903.97 ms |

All four columns gave the correct phrase in these comparisons. Both easy columns certified every winner. **The six-coordinate test could not certify any of the one-unit cases.** The direct 31-bit coefficient test certified the first four, then also failed at length 512. Those times are the cost before fallback. Balanced interpolation also certified all five easy cases at six coordinates and failed all five close ones. Across all 70 observations, 66 choices matched and 32 carried proofs. The four misses used three interpolation coordinates.

Times include projecting and scanning already generated integer inputs. Each of the two smaller length-30 conditions had three repetitions. Each larger condition was measured once. At the million-position scale the field stored 50.33 MB of prefix values and the direct method 251.66 MB, both in addition to the 125.83 MB mass array. These are simulated intervals, not a model reading a million words.

[All stress results](../results/dice_scale.csv) · [Independent integer check up to length 30](../results/dice_integer.csv) · [Implementation](../native/dice.cpp)
