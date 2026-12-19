# Which achievements survive a change of comparator?

[Audit rules](../LINEAGE.md) · [28 archived inputs and their hashes](../results/lineage_sources.csv) · [Analysis](../src/lineage.py) · [Checks](../tests/test_lineage.py)

**The attention writer deserves a controlled test. The generated solver has yet to outperform direct evaluation. The clearest application gains concern how a reader selects evidence and spends work.** This retrospective audit recomputes results from existing measurements. It uses no fresh inference or new people, books or articles.

## Hold the representation fixed

[Two novels](../../bookfield/README.md) used the same fitted 1,598,190 bytes per book for both routes. The reduction of 34.8× and 46.7× is against the original float16 keys and values of one virtual attention layer. The [matched CPU timings](../results/lineage_solver.csv) start from query projections. They do not pay for encoding text, training a generator, or building its shared lookup table. The table was already available to the learned route. The seconds spent fitting each memory are common.

| 256 query rows | Raw attention | Fitted, generated | Fitted, direct NumPy | Fitted, direct optimized | Direct advantage over generated |
|---|---:|---:|---:|---:|---:|
| Alice | 53.37 ms | 10.50 ms | 7.56 ms | 0.885 ms | 11.86× |
| Oz | 71.75 ms | 10.40 ms | 7.64 ms | 0.870 ms | 11.96× |

Over all novel positions, relative errors were 2.89% and 2.38% using the generated field, against 2.46% and 2.04% directly. Direct evaluation had lower measured cost and error at all six tested book and batch combinations. Optimized kernels explain part of the timing difference. Even the direct NumPy control was faster at 256 rows. These runs do not rule out a better implementation or a different equation.

## Vary the distribution of queries

[RAYS](RAYS.md) trains a compact response from derivatives. This changes how the book is **written**. The second model used to generate velocities in the original pilot is absent. A strong query here means multiplying a projection by two. This does not double the grid density or the number of words.

Let $E_{j,t}$ denote the sum of squared response errors of reader $j$ at strength $t$, and $P_t$ the corresponding reference energy. Assign fraction $p$ of queries to doubled strength, retaining the same empirical distribution within each strength. The aggregate relative error is

$$
e_j(p) = \sqrt{\frac{(1-p) E_{j,1}+p E_{j,2}}{(1-p) P_1+p P_2}}.
$$

The numerator difference is linear and the denominator is common and positive. With $D_t=E_{A,t}-E_{B,t}$ and opposite signs, the unique tie occurs at $p=D_1/(D_1-D_2)$. This is an exact reweighting of two measured workloads. It does not interpolate error at intermediate strengths.

| Comparisons of the selected derivative writer with direct fitting | Only ordinary queries | Equal mixture | Only doubled queries | Doubled share at tie, paired 95% |
|---|---:|---:|---:|---:|
| Relative response error | 5.62% vs 7.14% | 12.97% vs 12.27% | 14.45% vs 13.42% | 16.68% [15.94, 17.49] |
| Relative error of differences between books | 10.70% vs 13.02% | 18.96% vs 17.92% | 20.07% vs 18.66% | 15.11% [14.30, 16.03] |

Forcing both sides to use 256 rows gives a 15.41% response crossover. In the narrower retrospective control with exactly the same query directions, output refit and learning steps, adding derivatives helped at both endpoints. Errors were 4.55% versus 5.35% and 14.76% versus 16.89%. That control has no crossing. It is weaker than allowing the direct method to optimize over different training directions. Derivatives also require additional supervision. These two comparisons answer different questions.

The [calculations](../results/lineage_strength.csv) pair 406 questions at both strengths in 20,000 resamples within title. Titles and query encoder stay fixed. All 812 selected title decisions agreed with the uncompressed rule, which always selected the same book. That gave 77 correct at each strength. Fidelity here did not rescue a poor decision rule. No title-level population uncertainty can be inferred from these intervals.

## Require all competing readers to preserve earlier words

[ACACIA](ACACIA-BOOKS.md) compared a corrected forecast with a large family including independent choices of width. A reasonable concern is that the best independent choice can withdraw evidence. Restrict its local direct family to all 28 forward or joint rules, using exactly the same menu, including upstream predictions. Each of the 28 preserved every earlier position and broke no marked sentence guard. These are direct **selection** alternatives. They can share upstream features with the trial reader.

| Width | Selected | Best of 28 | Difference in percentage points | Simultaneous 95% limits |
|---|---:|---:|---:|---:|
| 48 | 787 | 787 | 0.00 | [−1.28, +0.17] |
| 112 | 1,137 | 1,152 | −0.83 | [−1.94, −0.06] |
| 224 | 1,298 | 1,302 | −0.22 | [−1.11, +0.09] |
| Mean across widths | 3,222 / 5,400 | 3,241 / 5,400 | −0.35 | [−1.09, −0.09] |

[Paired comparisons](../results/lineage_nesting.csv) reselect the rival within 10,000 whole-book resamples. Intervals above use four-comparison Bonferroni limits over the levels and mean. The separate marginal interval on the mean is [−0.96, −0.17]. The 3,241 figure allows different winners by width. Requiring **one** unchanged rival throughout gives 3,235 hits for the ridge rule, with −0.24 [−0.72, +0.04] against it on the mean. Restricting to 14 joint rules still leaves the 112-word deficit. The study does not demonstrate a win under any of those variants.

### Which misses could selection alone fix?

| Out of 1,800 | 48 | 112 | 224 |
|---|---:|---:|---:|
| Shown in full | 787 | 1,137 | 1,298 |
| Already possible among the proposed choices | 221 | 198 | 99 |
| Allowed in the book but outside the choices | 177 | 144 | 101 |
| Fits only if the protected cue rule is relaxed | 86 | 15 | 3 |
| Phrase itself exceeds the allowance | 230 | 7 | 0 |
| No matching phrase in the supplied text | 299 | 299 | 299 |

The [partition](../results/lineage_missed.csv) checks containment between success sets at the individual question level, using [whole-source ceilings](PROTECTION-BOOKS.md) and [original availability](../results/guten_test_availability.csv). The three columns have the same questions. Categories are disjoint **within** a column. This decomposition identifies where success first becomes possible, not the specific reason the proposal missed a phrase. Absent strings could involve content or formatting. No missing question is removed. Preserving cue sentences is important, so the guard cost is a diagnostic only.

## Price the complete service

[The queue trial](QUEUE-LIVE.md) timed new delivery of 10,000 distinct questions per collection. The shared queue's quality is measured against eight reads. Prices include one write per collection. The seven independent alternatives include policies using the same locator. We compare complete services and charge each for all its work. This cannot isolate the effect of removing the field from every policy.

| Collection | Queue seconds | Cheapest qualifying seconds at one point | Speed ratio | Strict parity |
|---|---:|---:|---:|---|
| 1 | 56.53 | 56.24 | 0.995× | Failed |
| 2 | 55.27 | 56.18 | 1.016× | Failed |
| 3 | 55.17 | 54.18 | 0.982× | Failed |
| All three, single policy | 166.98 | 166.80 | 0.999× | Failed |

[Reconstruction](../results/lineage_service.csv) matches time from setup and service receipts, and quality from per-article totals. Pooled F1 fell 0.573 points while correct source rose 0.270. In the strict comparison eight reads was the only qualifying independent policy and the trial failed. Reporting 4.61× there as a quality-matched speedup would be wrong. With one point allowed, the same competition and point winners resulted from including or excluding both hard-case checks.

Resample articles within each collection together 10,000 times and reselect the cheapest qualified rival. Hold the original delivery decisions and elapsed times fixed. With answer and source limits, the pooled trial passed quality 9,999 times and passed quality plus twofold speed **zero** times. With both difficult groups also included, those counts became 9,910 and four. A draw can pass on cost because faster competitors no longer qualify. This is a quality sensitivity analysis on saved measurements. It does not estimate repeated machine timing uncertainty.

## Distinguish paying for fewer reads from paying less time

[Recomputing the cost envelope](../results/lineage_adaptive.csv) across all pairs of fixed depths gave 81.67 F1 at 1,535 reads on 2,048 questions. The adaptive reader scored 85.39, a gain of 3.71 [2.63, 4.14]. With a one-point allowance the read ratio was 2.0009× [1.26, 3.17]. Of 10,000 article resamples, 3,282 passed quality, 3,620 passed the read ratio and 86 passed both plus a positive gain. Strict parity failed on the observed queue. These resampling frequencies describe the stability of a decision, not a probability that the hypothesis is true.

[Measured seconds](../results/lineage_adaptive_time.csv) were 16.37 versus 20.72 against a qualifying fixed reader with four quality limits, 16.24 against a second adaptive policy, and 15.17 against a qualifying fixed policy with only answer and source limits. The last policy does not satisfy the additional protections. The timing study cannot establish the 10,000-request goal.

## A published reader with released weights

[Reconstructed paired scores and clocks](../results/lineage_external.csv) use the saved discordant outcomes for quality, and 24 matched blocks of 32 for time. The 4,000 question draws and 5,000 time draws reproduce the original intervals. This checks recorded aggregates. It does not create an independent reproduction of the models.

* On 7,405 HotpotQA cases, the calibrated 0.10% policy got 7,231 pairs and [Beam Retrieval](https://aclanthology.org/2024.naacl-long.96/) got 7,220. The difference was +0.15 points [−0.07, +0.36]. On 1,252 two-hop MuSiQue cases, the corresponding counts were 752 and 643, +8.71 [6.63, 10.78]. The simpler score-gap method also got 752. Its errors did not coincide perfectly with the calibrated policy's.
* On the timed 768 HotpotQA cases, 752 versus 748 correct was +0.52 points [−0.13, +1.30]. Including loads, the 62.78 seconds beat Beam's 817.31 by 13.02× [10.91, 16.01]. The same-allowance score-gap policy got 752 in 67.51 seconds, a 1.08× [1.02, 1.17] ratio. A different allowance gave 752 in 54.57 seconds. Relaxing a risk target changes the contract.
* All three panels test selection of a supporting pair from supplied candidates. No full book, new answer generation or original learned velocity field is involved. [The service study](SERVICE.md) documents calibration error and transfer.

These numbers justify retaining the reader experiments under their actual claims. They cannot establish leadership on the three end-to-end goals.
