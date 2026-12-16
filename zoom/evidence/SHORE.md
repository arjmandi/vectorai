# How many samples does a million-site field need?

**With fixed accuracy for the entire vector of prices, the number of common sampling depths grows logarithmically in the worst case.** This statement concerns a particular family of bounded maximum scores, independent sites, nonnegative quadrature weights and depths chosen before seeing the site probabilities. It says nothing about how many passages an answer will need. Nor does it mean the total work is logarithmic. Returning one number per passage alone requires touching the output a million times.

[Question](../SHORE.md) · [Plan](../SHORE-PLAN.md) · [Proofs §§475–480](../THEORY.md#475-controlling-all-the-prices-at-once) · [Earlier measurements](STRIPS.md) · [Code](../src/shore.py)

## What is new in this calculation?

For each site, integrate how much inspecting it would help as the chance of inspecting any rival increases from zero to one. The earlier theorem bounded the error at each site separately. If a million sites each have an error of one millionth, the error in their sum can still be one. A useful budget for the whole field is the sum of absolute errors. This also limits the error in **every selected subtotal**, even if the subset is chosen after seeing the approximate prices.

* **An upper bound.** At each height, many possible winners suppress one another's influence. We bound all of those influences together over inspection probability. The resulting constant is independent of the number of sites. Sample uniformly in log odds, then replace nearby endpoint samples with a smaller positive rule that preserves a list of moments. The guarantee in real arithmetic is $10^{-11}$ times the highest possible score for the cases below. The proof extends to a fixed number of rewarded ranks with different constants.
* **A lower bound.** Consider lists with identical candidate scores but several possible probabilities of staying in view. As that probability doubles, the improvement happens at a smaller depth. One nonnegative sample can account for only a bounded amount of improvement summed over these scales. The full answer across scales grows as the logarithm of list size. This [necessity argument](../THEORY.md#478-no-fixed-positive-rule-can-avoid-logarithmic-growth) leaves open methods which inspect the data before placing samples or use non-quadrature calculations.
* **A specific limitation of the usual grid.** For one law in that family, ordinary Gauss–Legendre integration needs at least a constant times the square root of the list size even for a fixed, relatively loose tolerance. At one million sites the proof forces at least 357 Gaussian points to hold the error below 0.25. It does not assert that 357 suffice.

## A scalar check at a million and beyond

All sites have prior score one and can reveal zero or two with equal chance. They are retained independently half the time. The expected maximum has an [analytic formula](../THEORY.md#458-when-five-samples-miss-the-entire-gain). Equal site prices in this case make the sum of absolute errors equal to the absolute error of the total when the same calculation is used at every site. We can check a proposed resolution on that one formula without materializing the list. The total is approximately one for large populations.

| Sites | Proposed points | Observed error | Gaussian error at same number of points | Sufficient Gaussian order from product bound |
|---:|---:|---:|---:|---:|
| 16 | 17 | $1.93\times10^{-13}$ | Less than $10^{-50}$ | 8 |
| 512 | 49 | $1.64\times10^{-13}$ | $9.43\times10^{-30}$ | 33 |
| 2,048 | 57 | $1.79\times10^{-13}$ | $1.36\times10^{-10}$ | 65 |
| 65,536 | 81 | $1.78\times10^{-13}$ | 0.741 | 389 |
| 1,048,576 | 99 | $3.14\times10^{-13}$ | Almost 1 | 1,637 |
| $2^{32}$ | 153 | $6.10\times10^{-14}$ | Unmeasured | 119,511 |
| $2^{50}$ | 237 | $1.89\times10^{-13}$ | Unmeasured | 71,067,436 |

[Grids and error budgets](../results/shore_grid.csv) · [All 37 analytic cases](../results/shore_scalar.csv) · [Numerical audit](../src/shore_gauss.py)

At 1,048,576 sites the new calculation reduced 277 lattice locations to 99. These include 85 central points and seven on each side. The earlier 149-point calculation missed the total by $4.59\times10^{-7}$. With the same **number** of points as the new method, ordinary Gaussian integration gave only $2.33\times10^{-15}$ of a gain of one. The new estimate missed by about $3.13\times10^{-13}$. The locations matter.

The last column uses [QuadraSHAP, Proposition 3](https://arxiv.org/html/2605.05870v4#S3), applied to the two unit-height intervals with independent error allowances combined by the triangle inequality. These are sufficient orders from that bound or exact polynomial degree, whichever is smaller. They are **not minimum requirements or measured times**. At a million, using its 1,637 points gave an estimated absolute error of $3.84\times10^{-17}$. For smaller examples ordinary Gaussian integration often needed fewer points. The publication allows more general products, outside the probability structure used here. We have no direct hardware comparison.

At powers of two through $2^{20}$, the [independent Gaussian check](../experiments/shore_scalar.py) refines roots with 75-digit arithmetic and stops evaluating the analytic curve once the bound on all remaining weighted contributions is below $10^{-27}$. It also evaluates the new rule on its actual rounded coordinates and weights. The largest observed absolute error with the proposed points was below $3.20\times10^{-13}$ across all 37 laws and sizes. The $2^{50}$ case tests the **scalar expression only**. It is not a quadrillion-entry vector, and one of the rounded coordinates reached one. A software implementation with unequal sites, long products, or steep changes at that endpoint requires separate validation.

## What happens when we actually write every price?

We [computed full vectors](../results/shore_vectors.csv) up to 1,048,576 entries, on one processor thread. The two examples below both have known exact prices from exchangeability. The skewed law uses high-outcome probability 1/64 and prior 1/64. Each table cell gives the sum of absolute errors, then seconds for the entire calculation including sorting.

| Procedure | Depths | Symmetric, allowed 2 × 10⁻¹¹ | Skewed, allowed 1 × 10⁻¹¹ |
|---|---:|---:|---:|
| Five ordinary samples | 5 | 1.00 · 0.056 s | 0.984 · 0.055 s |
| Earlier local rule | 149 | 4.59 × 10⁻⁷ · 0.230 s | 1.41 × 10⁻⁸ · 0.263 s |
| New original grid | 277 | 1.15 × 10⁻¹¹ · 0.442 s | 1.17 × 10⁻¹¹ · 0.475 s |
| Compressed, ordinary arithmetic | 99 | 2.98 × 10⁻¹² · 0.137 s | 1.20 × 10⁻¹¹ · 0.176 s |
| **Compressed, compensated** | **99** | **3.13 × 10⁻¹³ · 0.293 s** | **1.30 × 10⁻¹³ · 0.409 s** |

The ordinary arithmetic missed the skewed target on both new grids. Preserving small product decrements and residuals of the sums fixed the observed miss, costing over twice as much as the fastest compressed path on this input. The compensated implementation passed all twelve known-vector comparisons at the six sizes. In the two other million-row cases its sum agreed with the independently evaluated endpoints to within $5.8\times10^{-14}$. That check alone cannot certify individual prices. The largest calculations have one timing observation per setting.

## Does this matter to a reader?

On the [first question of each of 20 editions](../results/shore_books.csv), all methods made exactly the 772 purchases selected by the 256-point reference. The five-point method took a summed 9.09 ms across the 20 cases, versus 22.01 ms for 49 compressed points, 58.48 ms with compensation and 87.93 ms for the reference. The schedule for preparing the grid was outside these times. No model calls are included. The engineering decision on this workload is to keep a cheap method available and reserve a stronger guarantee for cases that need it.
