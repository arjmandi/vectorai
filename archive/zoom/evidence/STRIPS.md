# When a million candidates need a different resolution

**A five-point rule chose all 772 of the reference purchases on 20 book requests. On a synthetic list of a million similar candidates it missed practically the entire value of inspection.** The useful change was where we sampled the equation. Concentrating samples near both ends of the interval recovered the total to within $4.6\times10^{-7}$ in the worst of three million-site trials. An independent polynomial calculation agreed more closely with the totals but took 31 to 45 seconds. The faster, approximate rule took 0.070 to 0.983 seconds.

[Research question](../STRIPS.md) · [Plan](../STRIPS-CLOCK.md) · [Mathematics §§452–458](../THEORY.md#452-a-single-polynomial-contains-all-variable-height-games) · [Measurements](../experiments/strips_clock.py) · [Reproduction](../REPRODUCE.md)

## Which information is being priced?

Each candidate is a paragraph the reader could inspect more closely. It has a predicted score if skipped and a distribution of possible scores if inspected. Consider a random set of rival paragraphs, retained independently with probabilities determined by how much reading each would consume. The reward here is the largest retained score, with zero available. The [book study](SCATTER.md) explains how this corresponds to expected quality at a random stopping time in an ordered reading.

Let $t$ be the chance of inspecting any rival. At a fixed $t$ measure the change in expected reward from inspecting a particular paragraph instead of skipping it. Integrating this derivative from 0 to 1 values the paragraph across random orders in which we might buy reviews. Together these prices sum to the change in expected reward from inspecting the entire list. Each site has its own price. Calculating only the sum is much cheaper and insufficient to select which sites to buy.

The forecast and the independent retention and inspection assumptions are part of the mathematical problem. We are testing how to solve it. A correct price can still be a poor predictor of an actual answer.

## Three ways to solve the equation

* **Evaluate the field at different depths.** With $n$ candidates the derivative is polynomial in $t$ of degree at most $n-1$. Gaussian quadrature with $\lceil n/2\rceil$ nodes is sufficient for an exact integral in real arithmetic. The cost of evaluating every site at every node can become quadratic.
* **Integrate a single polynomial and differentiate the result.** Sort the $L$ score events and divide the resulting height intervals in two recursively. The child intervals can share all factors from sites with no event between them. Compute the integral as a scalar and propagate derivatives back through these shared products. The [bound](../THEORY.md#453-a-near-linear-arithmetic-bound-for-all-integrated-prices) is $O(L\log^3(2L))$ arithmetic operations for all prices. [Small rational examples](../tests/test_strips_exact.py) also cover finite rank rewards. The [fast implementation](../native/strips.cpp) uses a symmetric trigonometric basis and floating-point convolutions for the maximum only. It is not a rational computation.
* **Spend resolution near the endpoints.** Evaluate on a uniform grid in $\log(t/(1-t))$. The [error guarantee](../THEORY.md#456-an-error-bound-for-numerical-resolution-independent-of-the-number-of-sites) scales with each site's score variation. It needs no factor depending on the number of rivals for that **individual** estimate. A [further cutoff](../THEORY.md#457-uniformly-discard-low-scores-when-rivals-are-certain-enough) avoids sorting and visiting low score events when the chance that every rival falls below them is small. This acceleration can be applied to either sampling rule.

## What happened on actual novels?

We took the first request from every one of the 20 test editions, including two versions of one narrative. Each had 512 candidates, eight already paid reviews and 13 predicted outcomes per remaining location. We priced the next group at a separate allowance per question. The [results](../results/strips_books.csv) sum the median of three single-thread measurements per question. Reference decisions use the 256-node computation, including its rounding.

| Price calculation | Time for all 20 | Largest individual discrepancy | Same purchases on | Reference purchases recovered |
|---|---:|---:|---:|---:|
| Initial derivative only | 8.49 ms | 0.000653 | 16 / 20 | 767 / 772 |
| Five Gaussian points | 9.69 ms | $2.06\times10^{-14}$ | 20 / 20 | 772 / 772 |
| Five with cutoff | **9.17 ms** | $2.06\times10^{-14}$ | 20 / 20 | 772 / 772 |
| 149 points in log odds | 54.33 ms | $2.86\times10^{-14}$ | 20 / 20 | 772 / 772 |
| 149 with cutoff | 45.01 ms | $2.86\times10^{-14}$ | 20 / 20 | 772 / 772 |
| 256 Gaussian points | 87.67 ms | Reference | 20 / 20 | 772 / 772 |
| Polynomial and reverse pass | 521.04 ms | $7.93\times10^{-14}$ | 20 / 20 | 772 / 772 |

All integral methods met the $10^{-8}$ discrepancy target. The cheaper initial derivative bought 774 reviews. It lost five reference purchases and added seven. These results concern one decision per edition, with no neural processing or document encoding in the timer. The previous [larger purchase study](SCATTER.md) used a shared allowance.

## How to make five samples fail

Give each candidate an initial score of one and equally likely reviewed scores of zero or two. Retain each independently half the time. The expected maximum at depth $t$ is $2-(1-t/4)^n-(1/2+t/4)^n$. Its total improvement tends to one. The derivative tends to zero at **every fixed positive depth**. Therefore any fixed collection of those depths with fixed weights misses nearly all the improvement as the list grows. The derivative at zero instead grows like $n/4$.

At 1,048,576 sites, even [160 Gaussian points](../results/strips_resolution.csv) returned only 0.0000154 of a total of one. Their first point was 0.0000561. The 149-point alternative started at $2.11\times10^{-12}$ and recovered 0.99999954. The error over the whole list is larger than the per-site error. The latter was only $4.38\times10^{-13}$ or less in this test. [Endpoint traces](../results/strips_boundary.csv)

## How large did we go?

Each [generated list](../results/strips_scale.csv) had two possible outcomes per site, with an initial score equal to their mean. The random case draws those two scores separately. The nearly tied case draws the two families around 0.5 and 1.5, with small differences in odds. The third is the symmetric example above. We tested seven sizes from 512 to 1,048,576. The table shows the largest. Times above 8,192 are single runs. Full-order Gaussian comparisons stop at 2,048.

| Distribution | Reference total | Five-point total | 149-point total error | Five, time | 149, time | Polynomial, time |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.000538668 | 0.000196048 | $1.02\times10^{-13}$ | 0.075 s | 0.070 s | 30.94 s |
| Nearly tied | 0.499990 | 0.000000008 | $1.20\times10^{-7}$ | 0.139 s | 0.983 s | 45.35 s |
| Symmetric | 1 | 0 | $4.59\times10^{-7}$ | 0.056 s | 0.231 s | 35.07 s |

The totals use a separate endpoint computation and, in the symmetric case, a closed form. The maximum absolute disagreement between the 149-point accelerated and polynomial site prices was below $4.4\times10^{-13}$ across the three largest problems. The polynomial totals differed from the independent calculation by at most $8.37\times10^{-11}$. No proof of an absolute floating-point guarantee follows from these checks.

**What made this fast?** On random scores the cutoff left only 7,820 events to sort out of 3,145,728. Without the cutoff the same 149 evaluations took 7.33 seconds. Near ties left over a million to sort. The 0.070 and 0.075 seconds on the random case are too close to rank from one run. In a separate [process per method](../results/strips_memory.csv), the accelerated 149-point rule took 0.079 seconds with a peak of 269 MB, including the interpreter and inputs. The polynomial calculation took 30.56 seconds with a peak of 850 MB. The clock includes sorting and returning a million prices. It excludes preparing the supplied arrays, the grid shared across questions, compilation and verification. [Machine and grid](../results/strips_hardware.csv)

**Decision.** For these small book menus, five evaluations suffice. For large unfamiliar distributions, measure endpoint behavior and use a tolerance on the quantity that matters. In particular a small absolute error per candidate can add up. The million-site cases show that better resolution placement can matter. They do not measure semantic accuracy on a million real passages.
