# Exactly how many samples are enough?

[Proposed task](../JASMINE.md) · [Full mathematical proof](../JASMINE-MATH.md) · [Additional control](../JASMINE-CONTROL.md) · [Integer certificates](../results/jasmine_certificate.json) · [Minimum counts](../results/jasmine_minimum.csv)

**Seventeen observations suffice, and sixteen cannot guarantee the same tolerance**, for one carefully defined attention problem. Suppose every head leaves at least 0.01% of its attention outside a selected passage. The writer must let the reader ask *later* how much a fixed preference would change if that passage were dimmed to any visibility. For the response with the original derivatives held fixed, the sharp guarantee is about 0.8844 parts per million of the allowed response scale. With one fewer observation the best worst-case error is at least 2.022 parts per million.

The word group, question, initial attention and scalar objective are fixed. A later visibility setting can be new. A new question or a different selection needs its own information. The actual change of a multilayer network can depart from the fixed-derivative response.

## From words to a function

In each attention head collect two numbers. Let $p_i$ be the mass on the chosen words and $x_i=1-p_i$ the mass outside. Let $b_i$ be the signed contribution of complete removal to the output projected on the original derivative. Multiplying the unnormalized weights of the chosen words by $v$ gives the contribution

$$
b_i\frac{x_i}{x_i+t},\qquad t=\frac{v}{1-v}.
$$

With initial visibility one, the effect is zero. At total removal, it is $b_i$. Summing gives a response curve $F(t)$. Take $B$ as an upper bound on the sum of absolute contributions. This choice avoids dividing by a sum which can vanish when signs cancel. The writer stores $F(0)$ and selected values $F(t_j)$. Under this convention the receiver has no hidden head parameters. The exact weights of a linear readout are in [the decoder](../JASMINE-MATH.md#a-decoder-that-can-be-used-without-solving-a-linear-system).

## The limits of resolution

The counts include the full-removal anchor. The error columns give certified upper or lower bounds in units of $10^{-6} B$, rounded outwards. Observations here are exact real numbers.

| Least outside mass | Values necessary and sufficient | Error at one fewer, at least | Error at that count, at most | Power moments for the unrestricted class |
|---:|---:|---:|---:|---:|
| 0.01 | 11 | 1.709 | 0.4444 | 53 |
| 0.0001 | 17 | 2.022 | 0.8844 | 519 |
| $10^{-8}$ | 30 | 1.415 | 0.8875 | 51,747 |
| $10^{-12}$ | 43 | 1.230 | 0.8887 | 5,174,600 |

The last column concerns **arbitrary signed measures** with the same bound on absolute contributions. Do not compare millions of power moments with a transformer containing only a fixed number of heads. For a finite small model it may be better to retain the original $x_i,b_i$. The lower bound for the visibility samples uses just $r+2$ atoms for $r$ interior samples. Without a positive lower bound on outside mass, no finite number of fixed samples guarantees better than half the response scale on the unrestricted class.

At 17 values with outside mass at least 0.0001, the [comparison of designs](../results/jasmine_risk.csv) gives worst errors of 0.8844 parts per million for the optimized positions, 1.854 for the classical elliptic comparison, 6.336 for logarithmic spacing on the transformed axis, 52.83 for logarithmic odds and 128,651 for equal visibility spacing. This shows why where we sample matters. The [classical comparison](https://arxiv.org/pdf/1909.06911#page=7) targets a different, unweighted objective.

## How to verify a lower bound

For any given settings, two inputs give exactly the same stored values and opposite errors at a chosen future setting. A nonlinear decoder cannot distinguish the two. A deterministic adaptive sampler also has to handle the branch on which every answer is zero. Its planned queries on that branch let the same pair be constructed. Equating the largest interpolation errors between samples gives the best worst-case design. Independent rational brackets certify how close any proposed design is to that optimum.

We verified [308 design records](../results/jasmine_risk.csv) with integer arithmetic, including bracketing the extrema between settings. On the optimized designs the largest absolute difference between the exported risk upper bound and the bound against all designs was below $6.4\times10^{-13}$. These bounds cover the whole continuum. They do not rely on testing only a dense grid. In a separate floating-point check on [65 adversarial pairs](../results/jasmine_pairs.csv), the largest discrepancy of a zero observation from zero was below $2.9\times10^{-14}$.

## Finite storage matters

At 17 observations and outside mass at least 0.0001 the [numeric checks](../results/jasmine_precision.csv) used 165,315 responses per format. Only the stored values were rounded to each format. All three readouts used double precision. The largest errors were $8.84\times10^{-7}$ in double precision, $9.22\times10^{-7}$ in single precision and $3.83\times10^{-4}$ in half precision. In the last case **153,756** responses exceeded one part per million. These finite tests are evidence for the implementation under the tested conditions. Only the exact-observation results above are continuum guarantees. The [proof](../JASMINE-MATH.md) includes amplification of bounded measurement noise.

An informative next test must measure the residual change in the actual network, the effect on which quotation wins, the bytes to store a curve and the cost of obtaining it. The exact sampling result by itself establishes no saving on a real request.

[Recompute with Python's standard library](../REPRODUCE.md#kw-certify-the-minimum-size-of-a-visibility-record) · [Relation to semantic zoom](../THEORY.md#917-what-a-visibility-curve-can-remember)
