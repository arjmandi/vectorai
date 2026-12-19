# Can an arbitrarily fine field rescue the book reader?

[Decision review](../../REVIEW.md) · [Frozen test](../GRID-LIMIT.md) · [Numerical assumptions and proof](../GRID-LIMIT-BOUND.md) · [From rankings to limits](../THEORY.md#1059-a-limit-across-every-resolution-for-one-frozen-reader) · [Replay](../REPRODUCE.md#ri-can-a-larger-grid-change-the-conclusion-on-four-novels)

**No, for this field and this passage score.** Hold one of the tested records fixed. Even if an expert knew the correct answer and selected the best resolution separately for each question, the best possible result for the generated field is **12 of 406**. Give the expert freedom to change the record, the way it was written and the velocity formula too, including a direct calculation. The maximum is **16 of 406**. A straightforward average of contextual features, using the same four-bit passage address format, succeeded on **231**.

This result includes **arbitrarily large** fine grids under the conditions below. It answers a narrower question than whether another differential equation could make a useful memory.

## The exact decision being tested

We gave the reader the correct novel. A success requires **any one** of the marked paragraphs among its first three. No generated answers, word budgets or semantic judgments entered the score. The four familiar books and all 406 questions are identical to the [earlier passage experiment](RESPONSE-AUDIT.md). The 105 questions with four marked paragraphs stay in the denominator. This is a lenient retrieval test, well short of retrieving all the evidence and writing an answer.

| Freedom allowed to the reader | Generated velocity | Known velocity |
|---|---:|---:|
| One record, one grid, best fixed selection | 7 | 8 |
| One record, best grid for each question with answer key | 12 | 12 |
| Best grid and record per question with answer key | 15 | 16 |
| Only fine grids, all records available per question | 9 | 9 |

The table shows maxima across four original writers and two ways of writing each address. Each number is both achieved by the matching retrospective choice and bounded from above under the numerical contract. Some individual writer bounds remain loose. The [per-record breakdown](../results/response_grid_fixed.csv) documents them. One fixed-size high result of eight came from **seven** nodes using the known velocity. The largest grid was unnecessary.

The earlier 184 choices gave at most 14 successes. Adding every intermediate coarse size and the new fine sizes raised this to 16. Of these 16, 11 were also found by the contextual average. The average found another **220** missed by every choice. Only five were unique to the entire expanded family. At best three of the 105 four-source questions had even one marked paragraph in the first three, compared with 63 for that average.

| Novel ID in the released panel | Questions | Upper limit, all choices | Simple contextual average |
|---|---:|---:|---:|
| 24 | 120 | 1 | 69 |
| 27 | 89 | 5 | 54 |
| 32 | 77 | 7 | 47 |
| 41 | 120 | 3 | 61 |

The difference between the most favorable limit and the simple average was **−52.96 percentage points** [−57.88, −48.03] in 20,000 paired within-book question resamples. In 10,000 paired book resamples the interval was [−55.98, −49.67]. These describe four familiar books. The mathematical limit on this panel does not depend on statistical significance. The comparison matches paragraph address precision. It makes no equal-compute or equal-total-storage claim.

[Choices by book](../results/response_grid_menu.csv) · [Counts by resolution](../results/response_grid_tally.csv) · [Paired uncertainty](../results/response_grid_effects.csv)

## How we checked sizes we cannot enumerate

1. **Small sizes.** We built all integer uniform grids from 2 through 256 nodes, once from the original second model and once from the known velocity. We reproduced the 510 tables in reverse construction order. Their results describe the original implemented calculation at these coarse sizes.
2. **All finer sizes.** We fixed the trained polynomial coefficients, the 8,193 logit-gap bins, 16 fourth-order Runge–Kutta steps and two alternative fixed sets of four-bit passage addresses per writer. A second-derivative bound limits the error of linear interpolation. Propagating these errors encloses every fine mass and therefore the possible score of every paragraph. For a fine grid this covers any partition of $[-1,1]$ including the endpoints with maximum spacing $1/128$ or less, including all uniform grids with at least 257 nodes. The [specified arithmetic errors](../GRID-LIMIT-BOUND.md) are part of the hypothesis.
3. **Independent checks against actual calculations.** We evaluated 257, 258, 261, 500, 512, 513, 777, 1,024, 2,049, 4,097 and 65,537 nodes plus the polynomial evaluated directly at each time stage. We checked **170,293,632** individual scores against the enclosures and found no violation. This sampled check supports implementation fidelity. The interpolation argument is what covers the unsampled sizes.
4. **From intervals to decisions.** Keep every paragraph whose upper score could reach the third-largest lower score. This safely overestimates the set of possible winners. In 4,649 of 6,496 question, writer, address and velocity combinations it fixed the top-three set completely. The largest possible set contained nine paragraphs. Even crediting every unresolved possibility as correct gave **zero additional questions** beyond the observed union in the overall comparison.
5. **No peeking at answers.** All forecasts and bounds were generated before joining labels. The 4,280 evaluated actions per question include the direct method and the two no-interpolation limits. The earlier 184 alternatives reproduced. The second pass matched the first, and the published replay reconstructs the numerical enclosures and all aggregate counts without the books.

[Table receipts](../results/response_grid_tables.csv) · [Velocity bounds](../results/response_grid_bounds.csv) · [Rank checks](../results/response_grid_checks.csv) · [Original solver](../../bookfield/src/attention_flow.py)

**What remains possible.** A different writer could preserve a useful distinction. A different score could read out information present in these vectors. A mixture of several responses is a different decision from choosing a ranking. A finer time discretization, rewriting addresses or changing the generator also changes the experiment. No claim is made for every numerical library, arbitrary floating-point error, or every equation. Increasing only the number of spatial field samples at question time is now ruled out as a rescue for this retrieval method on these data.
