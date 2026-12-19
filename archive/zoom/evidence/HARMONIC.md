# How many observations of the field are enough?

**Five were enough to choose what to read in this test.** Before seeing the correct choices, the adaptive solver could already justify that decision on most questions. It rechecked 273 of 10,901 at eight additional points. It spent **0.337 seconds** in all, versus **0.784 seconds** to compute every integral by the fastest complete method we tested. All 116,673 purchased passages, all 15,714,126 billed tokens and all final ranks agreed. In a separate audit we **proved the paid sets correct for the stored numerical inputs** using only integer bounds.

A simpler policy that used the first five points without checking also returned the right purchases here in 0.310 seconds. A rule using only the initial probabilities cost 0.032 seconds, made very different purchases and scored slightly higher in retrieval. The value of the new method is knowing when we can trust an expensive mathematical decision at reduced cost. The decision model itself remains a bottleneck.

[Plan](../HARMONIC.md) · [Frozen choices](../HARMONIC-CHECK.md) · [Development](../results/harmonic_choices.csv) · [Proofs](../THEORY.md#353-price-every-site-with-one-integral-per-frequency) · [Check the result](#4-an-independent-proof-of-the-actual-choices)

## 1. A better exact comparison

For each of 32 candidate posts, ask how much a new review could change its value when other reviews are already available with probability $t$. Integrating that rate from zero to one gives one number for each post. Under our [model](BRUSH.md), summing these numbers gives the total expected increase in discounted reward. Rank them divided by the square root of the token price. Pay in order while each review fits. A reader then uses only those actual responses to return a ranking. The method is a decision process. It cannot recover words missing from the source record.

We first [computed the total](CONSERVE.md) by counting the number of earlier rival scores with a discrete Fourier transform. The same transform can price all 32 candidates. Keep a running integral as we cross possible scores in sorted order. Each candidate's factor changes only at its **own** score events. Accounting for that jump gives the contribution accumulated since its last event. Other candidates need no update then. One sorted list serves all sampling depths. The odd transform size prevents a division by zero at a rival probability of one half. With 32 candidates the exact rate has degree at most 31. Sixteen Gaussian points determine its integral exactly in real arithmetic.

| Calculation on 10,901 forum inputs | Seconds for 32 prices per input | Mean absolute price error | Largest individual error |
|---|---:|---:|---:|
| Previous exact crossing | 4.247 | Exact in real arithmetic | See [checks](../results/harmonic_accuracy.csv) |
| **New exact sweep, 16 points** | **0.753** | < 10⁻¹⁶ | 5.92 × 10⁻¹⁶ or less |
| Eight points | 0.411 | 1.70 × 10⁻¹² | 1.23 × 10⁻¹⁰ |
| Five points | 0.277 | 5.15 × 10⁻⁹ | 1.24 × 10⁻⁷ |
| Two points | 0.151 | 2.27 × 10⁻⁶ | 3.76 × 10⁻⁵ |
| Frozen neural approximation | 0.213 | 7.05 × 10⁻⁵ | 0.00428 |
| Constrained neural approximation | 0.502 | 7.19 × 10⁻⁵ | 0.00421 |

[Costs](../results/harmonic_clock.csv) begin with the prior matrix. [Grid errors](../results/harmonic_grid.csv) compare every site with the independent 16-point count-tree calculation. The neural errors use the [unchanged inputs and trained parameters](../results/conserve_integral.csv). The new exact solver beat crossing by **5.64×** [5.61, 5.67]. Compared with this faster exact solver, the neural advantage is **3.53×** [3.47, 3.62] for uncorrected prices and **1.50×** [1.49, 1.52] for constrained prices. Two numerical points were both faster and more accurate than either neural approximation on this distribution. That result materially changes the case for using a learned generator.

Across 14,997 numerical problems the maximum difference between the new exact prices and crossing was under $1.4\times10^{-15}$. We included the 3,072 [earlier synthetic inputs](CONSERVE.md) and 1,024 new inputs with four response laws, including impossible background events, almost no information and an extremely unlikely observation. We tested the derivative and individual integral, the opening and end, 13 intermediate depths and the utility sum against independent calculations. Across these checks the largest absolute discrepancy was below $5.6\times10^{-15}$. The 1,024 new cases have no relevance labels.

## 2. When is more precision worth the work?

Imagine two expensive reviews near the purchase boundary. If the highest plausible value of the one we would skip still leaves it unaffordable after all guaranteed earlier purchases, further precision cannot make it eligible. Check that for every skipped opportunity. If one fails, also mark the already selected items it could overtake. Refine only the affected questions and check again. A final exact fallback ensures termination in real arithmetic. This handles varying costs, skipped expensive passages and ties. It must work across all questions sharing a budget.

The price range is available **before** the reader returns any reply. First bound the Gaussian rule's error on bounded degree-31 polynomials. Then condition on which competitors could actually cross a score threshold. The expected discount may depend on many fewer decisions. We derived an upper bound using their expected count, a convex function of that count and the original rank. We [verified it](../tests/test_harmonic_check.py) on small enumerated laws. No [measured interval](../results/harmonic_box.csv) missed the reference. On forum inputs, at five points accounting for rank reduced the average radius from 1.47 to 0.87 millionths.

We [selected the rule](../output/brush/harmonic.json) from timing and agreement on 2,244 questions about Android, physics and webmaster topics. No relevance grades entered that choice. Prior results on the nine target forums were known. The [complete decision comparison](../results/harmonic_purchases.csv) uses the same fixed per-queue budget and reader as before.

| Rule | Seconds through purchase | Extra calculations, questions | Changed paid sets | Changed winners | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Previous adaptive solver | 1.772 | See [prior study](PRECISION.md) | 0 | 0 | 35.582 |
| Exact integral, 16 points | 0.784 | All receive 16 | 0 | 0 | 35.582 |
| Basic polynomial bound | 0.581 | 139 | 0 | 0 | 35.582 |
| Movement bound without initial rank | 0.351 | 431 | 0 | 0 | 35.582 |
| **Selected movement and rank bound** | **0.337** | **273** | **0** | **0** | **35.582** |
| Always finish disputed prices exactly | 0.342 | 273 | 0 | 0 | 35.582 |
| Unchecked, five points | 0.310 | 0 | 0 | 0 | 35.582 |
| Unchecked, four points | 0.268 | 0 | 2 | 0 | 35.582 |
| Unchecked, two points | 0.183 | 0 | 293 | 1 | 35.574 |
| Frozen neural field | 0.235 | 0 | 2,609 | 83 | 35.637 |
| Probability rule | 0.032 | 0 | 7,323 | 243 | 35.646 |

The selected rule used 56,689 samples of the vector-valued field, versus 174,416 for full integration. No question required the final fallback. It was **2.32×** [2.30, 2.35] faster than the new complete solver and **5.25×** [5.17, 5.35] faster than the previous adaptive one. Building the shared tables anew for each community increased 0.337 to 0.524 seconds. The selected setup alone took 0.022 seconds. More detailed bounds after the first pass made a small difference compared with going straight to exact integration on the 273 disputed cases.

[Times](../results/harmonic_timings.csv) use one numerical thread, five shuffled passes, summed community medians. [Intervals](../results/harmonic_ratios.csv) are nominal 95% from 5,000 paired community resamples. Other processes shared this machine. The ARM-specific loop works with eight frequencies at a time. This is a local timing comparison. The proof does not imply any speed ratio. The 273 rechecks were necessary to establish the decisions with these bounds. All happened to leave the provisional answer unchanged.

## 3. Repeated reads of a full curve

If the user may request any progression depth later, compute the unique degree-31 polynomial at 32 cosine points once. This and the antiderivative took **1.573 seconds** over the same forum inputs. Preparing the predicted coefficients took 0.202 seconds uncorrected and 0.562 with the total correction. Asking each stored curve for both rates and solutions at the 13 probe depths took **0.0187 seconds** for the exact representation and 0.0704 for the raw neural one. The exact code stored antiderivatives, and the neural reader rebuilt prefix sums on each call. This difference is an implementation choice. The representation can also be changed for the neural reader. It is not evidence that more accurate polynomials are inherently faster.

**There are two distinct costs here.** Applying the equations to already supplied priors takes fractions of a second. In the [separate user-facing service](FORUM.md), reading the selected posts for the old neural method took 175.03 seconds and allocating them took 0.49 seconds. The new timing replays recorded replies. It neither repeats the physical reviews nor implies a 2.32× faster search service. The initial prior is still a powerful control.

## 4. An independent proof of the actual choices

Run from the study directory with NumPy, pybind11 and a C++17 compiler supporting unsigned 128-bit integers. The [3.29 MB numerical file](../output/harmonic-numbers.npz) contains no query or source texts, annotations or trained parameters.

```sh
python -m src.harmonic_integer output/harmonic-numbers.npz
```

The input convention uses stored binary numbers as exact fractions, normalizes the probabilities by their actual sums and retains the given discounts. The independent computation works on an integer grid of $2^{55}$ units. We bounded the cumulative price error from rounding probability vectors, heights, count recurrences and final sums by **4,506 grid units**, less than $1.26\times10^{-13}$. Using the worst endpoint for each purchase and non-purchase, comparisons involve only squares and products of integers. This makes no assumption that the empirical floating-point guard in the fast routine is sufficient.

All [223 blocks](../results/harmonic_blocks.csv), covering 348,832 prices, passed. Even the closest possibly affordable outsider required one more token than remained after guaranteed predecessors. A separate [verification](../results/harmonic_proof.csv) took **7.706 seconds** after opening the compiled extension. We also ran the standalone verifier on the saved file. If each production request required that independent integer proof at purchase time, the 0.337-second figure would not cover it. This establishes what the fast method returned on these inputs. It does not establish that the fast implementation will never fail on other inputs.

[Integer argument](../THEORY.md#356-an-offline-proof-about-the-actual-stored-numbers) · [Count implementation](../native/harmonic_integer.cpp) · [Rational tests](../tests/test_harmonic_integer.py) · [Run instructions](../REPRODUCE.md)

**What is new in this study?** The technical combination is a shared score sweep, site-specific jump payments, mover-dependent bounds and adaptive purchase checking. Gaussian quadrature for attribution also appears in [Quadrature-TreeSHAP](https://arxiv.org/abs/2605.04497) and [QuadraSHAP](https://arxiv.org/abs/2605.05870). [Hong](https://doi.org/10.1016/j.csda.2012.10.006) describes a Fourier treatment of Poisson-binomial probabilities. These references address related mathematical problems. We did not reproduce their runtimes on their respective tasks.
