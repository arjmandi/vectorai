# Can we choose a reading budget without drawing the whole field?

[Planned test](../ALDER.md) · [Derivation](../THEORY.md#851-integrate-over-possible-winning-scores) · [Implementations](../native/alder.cpp) · [Reproduce](../REPRODUCE.md#jr-solve-for-a-reading-budget-from-the-probability-of-a-higher-score) · [All timings](../results/alder_cost.csv)

**Yes. On 3,600 decisions with 128 possible outcomes per observation, the new calculation took 6.11 milliseconds.** The faster exact alternative took 60.14 ms. All decisions agreed, including the number of passages in each planned batch. Our target of a twofold reduction in planning time was exceeded. The saving was 54 milliseconds for the whole workload. Reading the actual passages takes seconds.

## Change the quantity we integrate

Suppose we know the current best answer. If we buy the next three reads, what is the chance that at least one will do better? We can ask that question at increasingly high thresholds. The area under the resulting curve gives the expected gain above the outside option. Each possible batch size has an outside option, including the best unpaid forecast. Subtract the cost of the batch and choose the expected winner.

The earlier [precision shortcut](CEDAR.md) tried to approximate every possible reply. Its error guarantee for the main two-round planner required more total work than directly evaluating the 128-bin model. Instead, we put upper and lower bounds on the **area** for every possible purchase count. The mean of each individual survival curve on an interval and its values at the two ends are sufficient for these bounds. Refine only intervals relevant to separating two plausible winners. Stop as soon as the best lower bound exceeds every rival's upper bound. An exact fallback handles unresolved finite cases.

## How much work did this save?

The 1,800 requests each had a first decision and a second after one observation. The planner could consider buying up to eight regions in total. The [full benchmark](../results/alder_timing.csv) uses the same states encountered by the 128-bin planner for every method, with precomputed posterior inputs, a shared observation law and shuffled order. Entries are medians in milliseconds over seven paired repeats on one Apple Silicon host. The last column compares the faster of the two exact algorithms to the new bound.

| Possible outcomes | Sort all events | Merge sorted lists | Bound areas, including fallback | Speed ratio |
|---:|---:|---:|---:|---:|
| 8 | 4.86 | **4.09** | 4.36 | 0.94× |
| 128 | 107.17 | 60.14 | **6.11** | 9.84× |
| 4,096 | 3,825.81 | 1,845.18 | **8.09** | 227.97× |

At 128 outcomes the paired ratios ranged from 9.74 to 9.99. The merged calculation processed 1,635,433 events. The new method made 165,831 marginal probes and 1,167,848 comparisons. There were no fallbacks. At 4,096 the paired ratios ranged from 223.23 to 229.45. There was one fallback costing 25,918 events. A probe and a merged event have different costs. Only the timer prices the full implementations.

Across four policies we checked **51,402** finite decisions, each with all its competing prefixes. For 8, 128 and 4,096 bins the fallback counts were 0, 38 and 59 out of 17,134, respectively. All selected the same count as the independent sorted calculation. The largest numerical excursion outside a bound was $7.55\times10^{-15}$. The comparison guard was $2\times10^{-10}$. The proof is in real arithmetic. [All counts and numerical checks](../results/alder_jobs.csv) · [Host record](../results/alder_device.csv)

When only one more observation is eligible, the simplest exact method uses a single search for a cutoff. It was faster at **all** three resolutions. At eight outcomes the direct algorithms won for all four planners. The saving comes from avoiding unnecessary precision in a many-way comparison. There is no reason to choose the largest field merely to obtain a bigger timing ratio.

## Do the words improve as we approach a continuum?

We let each resolution make its own decisions on the same recorded neural responses. On the main policy, expanding from eight to 128 bins changed 19 purchase counts and added two complete quotations. Continuing to 4,096, then to the continuous Gaussian model, changed **zero** purchases. The continuous model itself resolved all 3,600 decisions of the main two-round reader. Reverting to the finite 4,096-bin plan was necessary five times for a different, single-batch policy. [Trajectories](../results/alder_paths.csv)

| Observations in the planner | Joint input tokens | 48 words | 112 | 224 | Complete matches |
|---|---:|---:|---:|---:|---:|
| 8 bins | 613,992 | 665 | 938 | 1,098 | 2,701 |
| 128 bins | 616,814 | 665 | 939 | 1,099 | 2,703 |
| 4,096 bins | 616,814 | 665 | 939 | 1,099 | 2,703 |
| Continuous | 616,814 | 665 | 939 | 1,099 | 2,703 |

An [independent numerical integral](../results/alder_continuous.csv) checked 5,160 prefix values on 1,140 sampled states across the four policies. This includes 1,020 values on 120 states of the main policy. The largest reported quadrature error estimate was below $7\times10^{-13}$. These checks support the numerical calculation. The assumed distribution of hypothetical observations can still be wrong. More precision in that distribution does not add evidence to the book.
