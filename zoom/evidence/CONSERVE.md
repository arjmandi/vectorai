# Making the predicted contributions add up

**The numerical repair worked. Retrieval did not improve.** On 1,024 new extreme priors, computing the right total once and redistributing it within each site's limits cut the root mean squared error of the neural prices by **94.4%**. The largest total error fell from 0.224 to less than $7\times 10^{-16}$. On 10,901 forum questions the error fell by **1.84%** and the retrieval score fell by 0.016 points. A correct total for the wrong decision model is still the wrong objective.

[Question](../CONSERVE.md) · [Frozen choices](../CONSERVE-PLAN.md) · [Proofs](../THEORY.md#349-the-exact-total-from-one-sweep-through-the-observation-scores) · [Code](../src/conserve.py) · [Measurements](../results/conserve_integral.csv) · [Tests](../tests/test_conserve_curve.py)

## How to read the experiment

We reuse a [6,992-parameter network](BRUSH.md) that predicts an entire curve for each of 32 documents. At any probability of already having read its rivals, the curve estimates the additional value of reading that document. Integrating a curve gives a price for one extra read. Adding all prices should equal the improvement from seeing everything over seeing nothing. The neural estimate could violate this basic identity. The policy spends a fixed token allowance on high prices relative to the square root of cost. The expensive document scores are visible only for the chosen purchases.

The first new calculation evaluates the expected reward of seeing everything directly. A Fourier transform keeps track of how many rivals would rank higher than any possible observed score. It uses a single ordered sweep. A second calculation gives each site's value when no rival has been inspected. Together with a bound on each inspection's possible benefit, these observations define a set of feasible prices. We take the closest point in that set, measured in squared error. The true answer under the assumed response model is in the set. That proves its squared distance to the corrected prices cannot increase. The model still assumes at most one relevant document. Real forum questions may have several.

## 1. Which error changed?

Every value below is root mean squared error against the independent 16-point calculation, in **millionths of one unit of discounted reward**. The real inputs come from nine communities held out in the original neural experiment. Their earlier results were known. The other three sets each contain [1,024 new numerical inputs](../results/conserve_sources.csv) generated after freezing the code. They provide no new relevance labels.

| Input | Neural field | Same shift everywhere | Correct sum and limits | Also fix initial slope | Direct network, corrected | Probability rule, corrected |
|---|---:|---:|---:|---:|---:|---:|
| Forums | 154.42 | 151.58 | 151.58 | **151.58** | 207.52 | 6,023.29 |
| Ordinary random | 214.68 | 210.36 | 206.79 | **206.71** | 251.47 | 3,076.89 |
| Extreme gaps and ties | 4,572.47 | 4,219.61 | 257.67 | **256.32** | 277.65 | 710.32 |
| Two leaders | 606.12 | 582.76 | 551.05 | **550.57** | 910.51 | 2,395.54 |

The decisive step on extreme examples was to **limit what each document could receive**. A common shift exceeded an individual limit or went below zero on 9,056 of 32,768 coordinates. Bounds without enforcing the sum scored 4,571.52 even with the opening constraint. The whole repair reduced maximum individual error from 0.06071 to 0.00328. Across all 13,973 inputs the primary correction never increased row squared error above the specified $10^{-12}$ tolerance and every resulting coefficient satisfied its bounds. The [full coefficient and path checks](../results/conserve_probes.csv) are separate from the endpoint result.

On real questions, mean **absolute** price error went up from 70.51 to 71.93 millionths. The largest individual error within a question got worse on 3,554 of 10,901 questions. The projection is conservative only in its stated norm.

## 2. Can zooming in recover what is missing?

We checked continuous squared field error on the first 32 inputs of each of the 12 groups. Each degree-31 reference curve is determined by 32 independent evaluations at cosine points. We checked them against 13 further probes and the integral. The largest probe derivative discrepancy was below $1.5\times10^{-15}$. We integrated the squared difference **within each cell** with 32 Gaussian nodes. The signed projection identity agreed within $1.7\times10^{-17}$. All error columns below are again in millionths. The total is measured at the 13 probes, including points between the enforced depths.

| Correction on 288 forum inputs | Total trajectory RMSE | Individual field RMSE | Final price RMSE |
|---|---:|---:|---:|
| Original continuous curve | 646.73 | 197.79 | 156.04 |
| Constrained polynomial, final total only | 285.59 | 191.07 | 153.61 |
| Signed correction, one cell | 303.48 | 195.88 | 153.61 |
| Signed correction, eight cells | 9.13 | 193.19 | 153.61 |
| Signed correction, 32 cells | **0.91** | 193.06 | 153.61 |
| Nonnegative constants, one cell | 1,362.74 | 525.09 | 153.61 |
| Nonnegative constants, 32 cells | 1.80 | 193.49 | 153.61 |

Extra exact information about the **sum** can reconstruct the aggregate curve to high precision. [The proof](../THEORY.md#351-what-an-additional-resolution-of-the-total-can-buy) explains exactly why the signed solution's final individual prices cannot change as the grid gets finer. Opposite errors on two items can be invisible in the sum at every depth. Signed corrections violated individual bounds at some quadrature sample on seven of 288 forum rows and 15 of 32 extreme rows with 32 cells. Projecting each cell's means onto nonnegative intervals keeps every forecast legal. On the 32 extreme examples this reduced field RMSE from 2,344.5 at one cell to 259.6 at 32 cells. Its guarantee is relative to uncorrected piecewise constants. The [six resolutions](../results/conserve_path.csv) and [individual groups](../results/conserve_cells.csv) retain failures.

## 3. What happened to actual choices?

[The ranking test](../results/conserve_ranking.csv) keeps the neural reader scores, budget, 32 candidates and ordering rule unchanged. The two middle columns count questions with a different purchased set or a different final top-ranked document relative to the exact calculation. Scores average the nine communities equally. The time column sums the median of five shuffled one-thread runs per community, from priors to all 32 prices. It excludes text encoding, buying, reading and ranking.

| Price calculation | Seconds | Different purchases | Different winners | nDCG@10 |
|---|---:|---:|---:|---:|
| Exact crossing | 4.255 | 0 | 0 | 35.582 |
| Frozen neural field | 0.207 | 2,609 | 83 | 35.637 |
| **Field with correct total and limits** | **0.500** | **2,594** | **78** | **35.622** |
| Corrected direct network | 0.454 | 2,893 | 186 | 35.372 |
| Corrected probability rule | 0.294 | 9,830 | 362 | 35.489 |
| Original probability rule | 0.00029 | 7,323 | 243 | 35.646 |

The correction changed 1,157 purchases and 11 winners relative to the unmodified network. Relative to exact crossing the score difference was +0.040 points [−0.013, +0.096]. Relative to the unmodified network it was −0.016 [−0.032, −0.001]. Relative to the cheap prior it was −0.024 [−0.115, +0.058]. These are [nominal paired 95% intervals](../results/conserve_effects.csv) from 5,000 resamples of nine communities, with no adjustment for multiple outcomes or reuse of the forums.

The primary corrected calculation was **8.50× faster** [8.41, 8.58] than the exact crossing comparison in this run. [Component timings](../results/conserve_clock.csv) show 0.291 seconds for total and initial values, 0.0025 for integral projection alone, 0.506 for the entire corrected integral with fresh setup per community, 0.561 to produce complete corrected polynomial fields inclusive of drawing and 0.066 to read those completed fields at all 13 requested times. Preparing complete piecewise corrections at eight cells took 1.171 seconds and at 32 cells took 3.314. No user should expect these numerical ratios to carry through to an entire reader. Other jobs shared the computer. Timing intervals resample communities rather than hardware conditions. The [next exact solver test](../HARMONIC.md) asks how much of this apparent computational gain really depends on an approximate model.

**Decision.** Enforce totals when an application needs meaningful and bounded contributions. Keep the prior as a low-cost retrieval control. To discover a missing fact we need a new observation, a more informative representation of the relationships, or a more useful decision criterion. A more precise sum cannot by itself determine which fact is missing.
