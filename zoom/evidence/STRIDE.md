# How large a field can we actually solve?

**We visited, solved and checked all 68,719,476,737 positions of a synthetic scalar field.** The calculation took 29 minutes 42 seconds on one CPU thread. Using the same retained endpoints but filling the gaps by interpolation gave a root mean square error of 0.339 on a scale from −1 to 1. The accurate solution required access to the fine coefficients.

On a larger **implicit** domain with 1,125,899,906,842,625 positions, resolving one coordinate could require as few as dozens of anchor values or as many as tens of millions. We identified a family for which a solver can provably read the least possible number of values. This result needed a different algorithm to turn saved observations into a time saving.

[Question](../STRIDE.md) · [Settings](../STRIDE-TEST.md) · [Minimum count](../STRIDE-OPTIMAL.md) · [Arithmetic comparison](../STRIDE-BLOCKS.md) · [Proofs](../THEORY.md#704-how-much-of-a-path-certifies-one-value) · [Reproduce](../REPRODUCE.md#ht-check-field-precision-and-the-minimum-number-of-observations)

## What is being solved?

The [small learned reader](../FEATHER.md) can write an anchor value $u_i$, positive confidence $m_i$ and a nonnegative link strength $c_i$ at each token. Test the numerical layer on its own. With a missing edge at either end the scalar law is

$$
\dot z_i=m_i(u_i-z_i)+c_{i-1}(z_{i-1}-z_i)+c_i(z_{i+1}-z_i).
$$

A positive confidence at every site makes the stationary solution unique. This is a genuine gradient field in the space of **all** site values. An arrow on a two-dimensional page could show a slice. Both algorithms use numerical coefficients directly. No image generator, transformer or human judgments supply these data. The test anchors are deterministic binary fractions indexed by position. The ability to generate them again without a lookup table is an experimental convenience. It provides no evidence of compressing arbitrary books into a short seed.

## Complete traversal

Eliminate every block interior into its two endpoints. Solve the smaller remaining path, regenerate the inputs one block at a time, reconstruct every discarded value and check every equation. Only selected solution values are exported. No dense array of all results is allocated. Reported workspace covers the numerical vectors and those exported values. It excludes runtime, input probes, the separate cross-check and a stored source document.

| Mixed edges, all sites visited | Retained endpoints | Workspace, decimal MB | Seconds | Largest scaled residual |
|---:|---:|---:|---:|---:|
| 1,048,577 | 1,025 | 0.139 | 0.026 | 4.54 × 10⁻¹³ |
| 16,777,217 | 4,097 | 0.361 | 0.418 | 5.38 × 10⁻¹³ |
| 1,073,741,825 | 32,769 | 2.425 | 26.79 | 7.20 × 10⁻¹³ |
| 4,294,967,297 | 65,537 | 4.784 | 107.33 | 7.57 × 10⁻¹³ |
| **68,719,476,737** | **262,145** | **18.940** | **1,782.26** | **9.29 × 10⁻¹³** |

On the largest input the first pass cost 634.00 seconds, solving the reduced path took 0.011 seconds and reconstruction with checking cost 1,148.24 seconds. The scaling is consistent with linear work and square-root internal storage. Materializing even one binary64 number per point would consume just over 512 GiB. Additional arrays for the 8,192 probe addresses and the local cross-check used 65,536 and 1,835,008 bytes respectively. Durations are single observations on a shared machine.

The [residual argument](../THEORY.md#705-checking-a-path-larger-than-memory) gives an absolute error bound of $1.093\times10^{-11}$ everywhere on the largest input, including a conservative allowance for rounding. Against the independent tridiagonal solver the largest difference on the smaller cross-checks was $6.11\times10^{-16}$. Every sampled blocked value at all twelve sizes and regimes fell inside its local enclosure. The first development version of local elimination dropped the outward mass and load. It failed comparison. We corrected the recurrence and tested both contributions with exact rational solves before making these measurements.

[All traversals and interpolation errors](../results/stride_full.csv) · [Comparisons at each tolerance](../results/stride_checks.csv) · [Independent tests](../tests/test_stride.py)

## Reading one coordinate

Now use the larger implicit domain. The local solver knows the coefficient at the requested site and its incident edges. Each expansion incorporates another anchor from each available side. With bounded anchors, the unobserved values at the moving boundary are in [−1, 1]. Outward rounding gives an interval for every possible completion. Report the first midpoint that meets the requested tolerance. This access pattern would also work on a randomly addressable source with the same guarantees. It counts distinct anchor values, and may consult one additional incident edge. Computing an input that depends on a whole book would still require paying for the book.

Each of the first two regimes used 8,192 positions, including both ends. The fixed control receives the smallest common integer radius that worked for every observed query with this same test. It can choose its radius after seeing the results, including intermediate integers missing from our original grid. Both methods certified all requests.

| Tolerance | Mixed, adaptive | Mixed, fixed | Strong, adaptive | Strong, fixed |
|---:|---:|---:|---:|---:|
| 10⁻² | 18.88 | 42.99 | 153.40 | 170.94 |
| 10⁻⁶ | 48.88 | 84.97 | 420.05 | 444.84 |
| 10⁻¹⁰ | 78.64 | 124.96 | 686.75 | 716.74 |
| 10⁻¹² | 93.38 | 136.95 | 832.25 | 864.68 |

Mixed links gave a 2.28-fold reduction at the loosest setting and 1.47-fold at the strictest. Uniformly strong links made the optimal stopping distances similar, leaving just 1.04-fold at the strictest setting. Larger domains by themselves create little advantage for this form of adaptation. The decisive quantity is how much distant values can influence the answer.

[Adaptive access](../results/stride_local.csv) · [Every fixed radius](../results/stride_radii.csv)

## When a local calculation fails

Set all masses to one. In each of two higher-conductance regimes give 64 probes a radius of 131,072. At $10^{-12}$ both regimes failed every initial request, for different reasons.

* At $c=2^{22}$ the local intervals stopped narrowing enough. The true uncertainty due to missing values was below $1.61\times 10^{-28}$. Changing to [integer arithmetic on reflected weights](../THEORY.md#707-avoiding-loss-of-precision-in-the-long-range-case) resolved every request at the same cap, with error bounds below $1.14\times10^{-13}$.
* At $c=2^{40}$ **even perfect arithmetic** left worst-case uncertainty above 0.88249 at all 64 probes. Allowing a radius of 33,554,432 resolved all of them at the requested tolerance. A generated picture could guess the missing anchors but could not give this guarantee from the smaller observation set alone.

[Reflected solver](../results/stride_green.csv) · [Smallest symmetric radii](../results/stride_limits.csv)

## What if we inspect arbitrary addresses?

The contribution of each input is positive and largest at the requested site, decreasing along each arm. Select the coordinates with the largest weights. Without seeing the remaining anchors, we can set all of them to +1 or all to −1. The two completions have identical observations but differ at the output by twice the weight omitted. This gives both an achievable error and a lower bound. It also covers adaptive inspection. The argument permits **any bounded input** and no other information about unseen values. It does not apply when the reader knows the generating formula or already has a summary.

| Target at the midpoint | Minimum inputs at $c=2^{22}$ | Minimum inputs at $c=2^{40}$ |
|---:|---:|---:|
| 10⁻² | 18,863 | 9,657,742 |
| 10⁻⁶ | 56,589 | 28,973,226 |
| 10⁻¹⁰ | 94,314 | 48,288,710 |
| 10⁻¹² | **113,177** | **57,946,452** |

At the hardest midpoint, the best set with one fewer value leaves more than $1.00000009\times10^{-12}$ uncertainty. The minimum successful set leaves under $9.999997\times10^{-13}$. We bracketed the two masses with integer operations, then computed an answer using only the selected inputs. The rounded output passed at the minimum count for **all 512 cases** across both regimes, four tolerances and 64 sites. In the repeated setting the number of input observations is exact. The elapsed cost depends on how the input weights are evaluated.

[Proof of optimality](../THEORY.md#708-the-least-possible-number-of-observations) · [Per-probe certificates](../results/stride_windows.csv) · [Eight settings](../results/stride_optimal.csv) · [All subsets through nine sites](../tests/test_strata.py)

## Can optimal access also save time?

The first minimum-count implementation used a wide multiplication at every site. It took **13.95 seconds** for the 64 most demanding queries in a single measurement. The older reflected formula used more observations but took 5.21 seconds. This made arithmetic the next obstacle.

The revised implementation reuses 256 powers of the same decay to accumulate a small block exactly in integer units. It needs the wider recurrence only between blocks. Its shared power table is 4,112 bytes per regime. It contains no observations. The [rounding argument](../THEORY.md#710-using-fewer-wide-multiplications) charges the loss of precision inside each block. This reader also reached the minimum count and certified the rounded answer in all 512 cases.

At $c=2^{40}$ and tolerance $10^{-12}$, we cycled through all six orders of three implementations on the same 64 queries. Each cell below describes one batch, with counts averaged per question. Ranges give the minimum and maximum times across six cycles. All methods met the tolerance in every cycle.

| Method | Distinct inputs | Visits | Median seconds | Range |
|---|---:|---:|---:|---:|
| Original successful reflected radius | 63,963,137 | 67,108,865 | 5.197 | 5.048–5.769 |
| Tighter reflected radius | 55,967,745 | 58,720,257 | 4.513 | 4.396–4.705 |
| **Minimum window, shared powers** | **55,230,212** | **55,230,212** | **3.635** | **3.537–3.736** |

The median includes table construction, planning and conversion to a checked binary64 answer. The method was **1.24× as fast as the tighter comparator** and 1.43× as fast as the earlier one. The tighter comparator read just 1.34% more distinct positions. Most of the speed difference requires an implementation explanation. This benchmark uses a cheap algebraic source. Reading a file or constructing neural coefficients could give a different ranking. Repeated timings on these same probes cannot establish a population interval.

[Block checks](../results/stride_blocks.csv) · [Every timing](../results/stride_clock.csv) · [Replay](../experiments/stride_verify.py)

## What carries over to language?

This supplies a principled stopping rule for a fixed equation at one known address, and a way to distinguish a lack of precision from missing information. A book poses two more problems. A useful anchor can itself depend on distant words. And a correct answer here could still lose to an unread address elsewhere. Even with perfect coefficients, [one chain has a rank limit across a cut](../THEORY.md#701-what-the-local-evidence-equation-represents). More samples cannot remove that restriction. The next comparison needs the trained reader, the source reconstruction and a joint measurement of what it costs to find the right place and read it.
