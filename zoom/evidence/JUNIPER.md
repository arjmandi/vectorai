# Can a single update coordinate thousands of zoom levels?

[Original comparison](../JUNIPER.md) · [Path law](HICKORY.md) · [Exact calculation](../THEORY.md#878-an-exact-finite-tilt-with-adjacent-data) · [Stability retest](REDWOOD.md)

The [2,048-level graph](../results/juniper_scale.csv) has about $9.32\times10^{1313}$ different ways to expand a display. Its probability tables fit in 16.8 MB per set, plus workspace. With 16 proposals the new rule lowered the maximum leverage divided by rank to **1.011**. One is optimal. The previous ordinary rule reached **3.329** in about a second less. A more competitive alternative ran into numerical trouble that required [a separate replay](../results/redwood_replay.csv). The first comparison with that alternative is unreliable. [The corrected method reversed the outcome](REDWOOD.md) on all four deep graphs.

## What changes in the equation?

The design problem asks how to weight every legal sequence so that a small average error controls errors in unusual paths. A larger leverage means a path is poorly represented. The equation increases the probability of such paths. The old rule multiplies probabilities by leverage divided by the rank. As the number of views grows, a single local issue can hardly move that ratio.

Instead multiply by $\exp(h\ell)$, where $\ell$ is leverage and $h$ is a proposed step length. Divide by the total mass. Because leverage is additive across adjacent levels, ordinary forward and backward sums give all the new probabilities. The full distribution remains Markov after this update. We check the determinant increase, charging a trial even if rejected. We [proved a convergence bound](../THEORY.md#879-a-finite-step-convergence-guarantee-without-enumerating-paths) in exact arithmetic. The bound can be loose. At any iteration the reciprocal of the observed ratio gives a more useful lower bound on determinant efficiency.

Consider two independent options at each level, with probabilities 0.75 and 0.25. An exponential step of size $3\log(3)/8$ makes the two options equally probable **at every level in one update**. On the [2,048-level binary check](../results/juniper_binary.csv) the old rule left the first option at 0.749756. The exponential update differed from 0.5 by less than $2\times10^{-16}$. We knew the right step for this example. The synthetic and real comparisons used a general rule with backtracking.

## What did we measure?

On [512 small graphs](../results/juniper_check.csv) with 9,448 legal paths, the updated probabilities agreed with explicit enumeration to $2.23\times10^{-16}$. The divergence and change of log determinant were within $5.83\times10^{-16}$ and $3.20\times10^{-14}$. The derivative check differed by at most $3.43\times10^{-11}$. There were no violations of the tested small-step inequality.

All methods start with uniform probabilities on paths. The alternative extrapolates along the same derivative by a variable step in adjacent probabilities. All columns show the final ratio at **16 proposals**, including rejected moves. Times include construction of the initial law, the measurements and all proposals on the indicated synthetic graph with 32 choices per level. They exclude output and earlier generation of the graph.

| Levels | Ordinary | Extrapolated | Exponential | Ordinary seconds | Extrapolated seconds | Exponential seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2.423 | 1.075 | 1.019 | 0.80 | 0.37 | 0.90 |
| 512 | 2.922 | 1.111 | 1.021 | 1.61 | 0.76 | 1.80 |
| 1,024 | 3.134 | 1.113 | 1.015 | 3.24 | 1.52 | 3.60 |
| 2,048 | 3.329 | 1.114 | 1.011 | 6.51 | 2.75 | 7.23 |

The [specified check](../results/juniper_paired.csv) passed for both controls on these four rows. The median ratio of their excesses above one to the new excess was 118.29 for the ordinary rule and 6.48 for the extrapolation. These are factors of reduction in a **numerical gap**, not in time. Even at 2,048 levels, extrapolation moved fastest at the outset. Two proposals took it to 1.115, while both exponential proposals were rejected. A hybrid deserves testing.

## Two reasons to keep the older rule available

* **Numerical failure distorted the competition.** Of 64 extrapolation attempts on these four deep graphs, 45 failed the probability tests. Of 64 exponential attempts, four failed the rank consistency check and another 28 were turned down by the gain test. The [stability study](../REDWOOD.md) replays the original failures and centers the calculation before conditioning. This is necessary to distinguish a useful equation from a better implementation.
* **The smaller article graphs are different.** On 1,263 real three-level fitting graphs the median ratios were 1.0095, 1.0139 and 1.0158 in column order. Exponential beat ordinary on just 35. On the other 384 it won 14 times. All three methods were already below 1.10 on all 1,647 graphs. The original rule was faster in aggregate than the exponential rule, and more accurate on 1,598 of the 1,647. We retained that training design. [Aggregate counts](../results/juniper_summary.csv) · [Every graph](../results/juniper_menus.csv)

These computations protect forecasts for additive path scores. They count possible selections sharing the same information. They neither store that many separate facts nor establish that a summary improves with numerical resolution.
