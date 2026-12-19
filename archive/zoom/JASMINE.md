# How many observations describe every visibility of the same words?

[Gap review](GAPS.md) · [The language-model probe](ORCHID.md) · [Mathematical argument](JASMINE-MATH.md)

**Problem.** The writer has log-gate sensitivities and attention probabilities for a fixed set of words. A reader later chooses how much to dim those words. Is it possible to give the reader a small list of responses today, from which it can answer **any** later visibility setting to a specified tolerance? Which settings should the writer use? Could an adaptive choice of the settings during writing improve the worst case? These questions concern one particular field before the reader makes a decision about text. We cannot infer arbitrary new evidence sets from numbers for just one set.

The response of the heads with fixed output derivatives is a sum of saturating functions. For one group of words let $x_i$ be the mass on its complement in head $i$, and $b_i$ the contribution to a full removal. For remaining visibility $v$ set $t=v/(1-v)$. The stored response curve is

$$
F(t)=\sum_i b_i\,\frac{x_i}{x_i+t}.
$$

Allow either sign. Require $0<a\le x_i\le1$ and $\sum |b_i|\le B$. Give the writer one sample at full removal and $r$ additional positive samples. The decoder only receives the resulting scalars, known range and observation convention. Under an adaptive convention it can regenerate the sample positions from the observations. No information can be conveyed by freely choosing a sample position as a function of hidden data.

**What to prove.** Determine the sharp absolute error for linear, nonlinear and sequential deterministic methods that must support every subsequent $t$. Give an implementable design and matching adversarial examples. Treat disappearing complement mass, finite data types and a restricted number of heads separately.

**Numerical checks set before solving the design.**

- Compare the minimax design, equal spacing in visibility, a logarithmic grid in the gate odds, a logarithmic grid in the transformed coordinate, and a polynomial expansion with the same count of measurements. Try complementary masses down to $10^{-2},10^{-4},10^{-8},10^{-12}$. Use 0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64 additional samples. Find the smallest count giving maximum error $10^{-2},10^{-4},10^{-6}$ in units of $B$. Separate the mathematical guarantee and actual roundoff.
- Independently check the predictor on point masses, signed discrete measures and indistinguishable pairs. Check interpolation at both endpoints. Use high precision to certify the largest error from above and the best attainable by any competing design from below. Include numerical conditioning of the readout, particularly when the requested error is below float32 precision.
- Use this as a test of mathematical resolution. Check actual transformer sensitivities, storage and decision effects in a separate experiment. It is not a twofold service-speed claim. An accurate surrogate of a head still needs to predict useful information and beat a direct reader.

**Prior work.** The proof uses classical rational Chebyshev functions with prescribed poles, as in [Borwein, Erdélyi and Zhang](https://doi.org/10.1112/jlms/50.3.501). Related questions include [Moussa's minimax relative separation of the Cauchy kernel](https://arxiv.org/abs/1909.06911) and [rational Krylov selection for Stieltjes functions](https://arxiv.org/abs/1908.02032). Here the error is absolute in predicted preference. We specify the allowable observations, include the full-removal sample and give a worst-case decision for an unknown future query. Priority for a general approximation theorem is not claimed.
