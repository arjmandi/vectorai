# Can we certify every price of a million-position display?

**We can return the exact price-optimal set for every finite nonnegative binary64 price under an independent evidence law.** This fixes two different numerical problems. First, two reference calculations can assign almost identical rewards to different sets. Second, even a correct sequence of sets can give the wrong answer at a price extremely close to a change. The correction takes additional work when building the index.

[Original comparison](MILLION.md) · [Audit plan](../DYADIC.md) · [Price follow-up](../DYADIC-PRICE.md) · [Exact derivation](../THEORY.md#287-exact-price-supported-sets-for-independent-marks) · [Implementation](../src/dyadic_price.py) · [Reproduction](../REPRODUCE.md#bi-exact-prices-in-an-independent-field)

## What is being certified

Assume every mark is independent, its probability is the input float interpreted exactly and words have positive integer costs. Among subsets of a document, maximize the probability that all marks fit the display minus the word price times total cost. At a tie return fewer words. The reader might have estimated the wrong probabilities. The true marks might be correlated. The supplied source address might be wrong. The guarantee covers none of these. It is also a different guarantee from maximizing a score under a hard word cap.

A winning display is a prefix ordered by log probability gained per word. Adjacent rates can be compared by raising rational survival probabilities to integer powers. Adjacent probability switches have a common factor from all later spans. Cancel this factor **before** comparing the possible gain per word. Use conservative integer intervals for fast decisions and multiply exact dyadic fractions only when needed. This is a more precise reference for the [original comparison](../results/anchor_scale.csv).

| [Falling-rate input](../results/dyadic_small_test.csv) | Compared costs | Original disagreements | Exact check agrees with compiled version | Exact check agrees with all-budgets version |
|---|---:|---:|---:|---:|
| 32 positions | 33 | 25 | 25 | 0 |
| 128 positions | 129 | 100 | 100 | 0 |
| 512 positions | 519 | 413 | 413 | 0 |

The conflicting sets involved 85,599 individual position decisions. They arose in comparisons using transition probabilities falling to $10^{-71}$. Near equality on the reward did not imply the same text. We retain the slower calculation and all original results. For these cases it should no longer serve as a source of ground truth.

## Stress test

Produce the entire sequence without generating any dense matrix. Compare every position at every cost where a set changes by recording its first and last differing arrival, then adding these differences up. This covers all 1,134,482 compared costs across 28 synthetic instances for each of the two floating solvers. [Neither method](../results/dyadic_compare_test.csv) disagreed with the exact **set list**. The intermediate sort can disagree. In the largest nearly tied problem, 1,006,093 sorted positions differed in the prior code. All positive marks ultimately arrived together, making these changes irrelevant to the price-supported list.

| 1,048,576 positions | Supported views | Prior compiled s | Local float s | Integer audit s | Bytes for final price index |
|---|---:|---:|---:|---:|---:|
| Falling rates | 989,994 | 0.504 | 0.094 | 5.550 | 23,994,176 |
| Nearly tied | 2 | 0.300 | 0.178 | 5.031 | 4,194,336 |
| Unit costs | 2 | 0.337 | 0.170 | 2.350 | 4,194,336 |
| Independent | 12 | 0.341 | 0.161 | 8.380 | 4,194,536 |

The two floating times are medians of three trials. The [integer audit](../results/dyadic_work_test.csv) is a single pass in Python. Its process high water across these instances was 583.2 MB. Its arrays also include the original models and comparisons that were live in that process. The last column is from the separate [price conversion](../results/dyadic_price_test.csv). It counts the four arrays needed at lookup time, excluding object overhead and source data. The conversion study, including millions of probes, reached 957.6 MB peak process usage.

## A single number per change

The display grows just below a positive switch $s$. Store the least binary64 number $k$ at least as large as $s$. For any representable price $x$, the test $x<s$ now equals $x<k$. Check that the preceding representable number is smaller than the exact threshold and that the stored number reaches or exceeds it. This [argument](../THEORY.md#288-an-exactly-rounded-slider-at-any-machine-price) holds even for two close switches that give the same machine key. No machine price can select their intermediate view. The index searches the keys directly.

For the falling law the second run took 5.562 seconds for certified construction, 0.694 for conversion and 0.652 for an independent integer boundary audit. Each of the 989,993 switches has its own key. The integer intervals sufficed throughout these four large problems. The tests force the exact fallback too.

| [Price lookup on the falling law](../results/dyadic_probes_test.csv) | Errors on 2,969,979 boundary probes | Errors on 1,000,000 log-uniform requests | Median seconds on those million requests |
|---|---:|---:|---:|
| Previous log-price lookup | 1,476,507 | 0 | 0.156 |
| Local floating arithmetic | 1,102,623 | 0 | 0.154 |
| Rounded keys | **0** | **0** | **0.150** |

The hard test asks once at each threshold key and once on either side at the nearest representable price. A million independent requests used exponents uniform from −80 to zero in base ten. These two workloads provide different evidence. Nearly half of the first set exposed a numerical issue. **No such loss appeared on the broad test.** Both the old scalar implementation and its batched counterpart gave the same answers on the boundary probes. Median times cover five vectorized passes through price validation and lookup of view indices. They exclude materializing the text. The additional up-front cost buys reproducibility near changes. It need not pay for itself through faster searches.

The [enumeration](../tests/test_dyadic.py) and [rounding tests](../tests/test_dyadic_price.py) cover exact rational breakpoints, equal rates, zero-probability positions, floating underflow, very large word costs, adjacent floats and missing releases. To use the result for a learned document reader one would need a defensible independent probability law. The [shared display](SOLE.md) can contain both a nonlinear combination of statements and a real budget. The above proof does not transfer to that objective.
