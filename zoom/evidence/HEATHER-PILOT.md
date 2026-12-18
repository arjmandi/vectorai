# Can we measure which words attract attention as the question comes into view?

[Study](../HEATHER.md) · [Device plan](../HEATHER-PILOT.md) · [Resolution proof](../THEORY.md#1044-bounds-for-every-resolution-without-a-second-language-model-call) · [Measured paths](../results/heather_pilot_laws.csv) · [Repeated observations](../results/heather_pilot_checks.csv)

**Some words received more probability in the interior than at either end.** On four unmarked passages of one fitting book, 98 of 624 inspected coordinates had a maximum strictly inside the path. The sampled coordinates include likely extremes and the outside entry. This is a numerical test. No new question has been graded by these measurements.

## What moved?

Read the same source with an actual question and a fixed neutral request. In each head the two measurements give probability distributions. At half exposure the interpolated probabilities are proportional to the geometric means of the endpoints. Repeating that step evaluates a finer grid without an extra language model pass. A word can gain mass if its competitors lose more. The path is an explicit mathematical choice. The model was observed at its two ends.

| Number of intervals | Largest missed peak among sampled coordinates |
|---:|---:|
| 1, use endpoints only | 0.00359778 |
| 2 | 0.00137676 |
| 4 | 0.00137676 |
| 16 | 0.00003174 |

We checked 72 paths using three layers, three heads per layer and two probes per passage. Independent bisection located the peaks. All checks of the tangent and range bounds passed. The largest error in the numerical derivative check was below $1.8\times10^{-10}$. Each production feature pools every layer and every head. Against [double-precision reconstruction](../results/heather_pilot_comparison.csv), the largest discrepancy across the pooled subword measurements was below $9\times10^{-8}$.

## Could an unrelated suffix affect a result?

All eight suffixes matched the frozen reader with the same attached prefix. Repeating them in reverse order changed no measurement. A final token intervention changed the final state but no prior position. Reconstructing the sampled attention from the normalized queries and keys in double precision changed a probability by at most $2.10\times10^{-7}$. Four of eight independently processed **joint** sequences had a different hidden-state hash. The maximum absolute logit difference was 0.59375. None changed the next winning token. This does not guarantee identical outputs for every future input.

## Cost and storage

| Prefix tokens | Source words | Prefix time | Fixed suffix | Actual suffix | Field alone | Through storage |
|---:|---:|---:|---:|---:|---:|---:|
| 79 | 54 | 450 ms | 149 ms | 153 ms | 94 ms | 848 ms |
| 480 | 388 | 1,686 ms | 165 ms | 168 ms | 30 ms | 2,055 ms |
| 3,400 | 2,669 | 13,381 ms | 247 ms | 254 ms | 87 ms | 14,003 ms |
| 330 | 263 | 1,248 ms | 153 ms | 164 ms | 9 ms | 1,581 ms |

[Individual clocks](../results/heather_pilot_timing.csv) include fresh calls from the loaded four-bit reader. The first call can include compilation. CPU preparation and fitting ran concurrently. The checks against independent calls and numerical references followed these clocks. An independent process reproduced the receipts excluding timing and memory readings.

The [largest relative Euclidean change](../results/heather_pilot_storage.csv) reached 0.02526 with the logarithmic byte code and 0.000177 or less with half precision. The winning word by raw question attention stayed the same in these four examples for both probes. Follow up with [five passages per query and scaled half precision](../HEATHER-READ.md), and check winners across the whole set using strict enclosures for rounding.
