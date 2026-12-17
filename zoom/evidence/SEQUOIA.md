# Padding almost erased the margin for a twofold reduction

[Design](../SEQUOIA.md) · [Widths and proof](../THEORY.md#910-paying-for-two-widths-at-a-time) · [Groupings](../results/sequoia_summary.csv) · [Stages](../results/sequoia_stages.csv) · [Bounds](../results/sequoia_proof.csv)

**One regrouping and dense operations on the real rows reached 48.62% of full reading.** On the same 2,048 passage pairs, the previous schedule spent 61.72%. These numbers are ratios of matrix multiply-adds. The saving is small enough that the overhead of the schedule could consume it.

We kept the [same words](POPLAR.md) at seven sixteenths of passage work with both final messages. That reader scored 88.44 F1 against 89.20 for the original full reader on the second development group. This study uses the positions alone. It does not recompute the answers.

## Why ordinary sorting was insufficient

The first layer needs keys and values from every original word, even if few receive an update. The next five layers use the early survivors. The same transition occurs at layer seven. A long document may have a short useful passage. When that request runs alongside one with many useful words, the entire rectangle can pay for *both* maxima.

Group the first six layers by the number of early survivors, breaking ties by incoming length. Group the last six by the final number of survivors. Reorder intermediate states once. An exact two-group exchange can repair some of the remaining waste. An alternative executes all dense layers only on real rows and keeps the rectangular products for attention. Apply the same convention to the full reader for each comparison.

## Second group, 32 inputs at a time, widths rounded to eight

| Method | Full reader, trillion | Same order | Sort by outgoing width | After local exchanges | Lower bound | Fraction after exchanges |
|---|---:|---:|---:|---:|---:|---:|
| Rectangular throughout | 8.432 | 5.204 | 4.237 | 4.225 | 4.204 | 50.11% |
| Compact dense rows | 8.181 | 4.059 | 3.981 | 3.978 | 3.973 | **48.62%** |

The ideal unpadded reader needs 8.141 trillion and the selected positions need 3.951 trillion. Compact rows and regrouping therefore cost **48.86%** even using the ideal full reader as the denominator. Without any regrouping, compact rows alone use 49.61% of their corresponding full reader. The middle layer holds 230,207 real rows, about 176.80 MB at 16 bits per component and 384 components per row. The amount of traffic, number of copies, arithmetic precision and cost of preparing groups depend on the implementation.

[The proof](../THEORY.md#911-certify-the-quality-of-a-rectangular-grouping-without-finding-its-optimum) separately prices combinations of the two widths and their products, then certifies the price with integer arithmetic. The best rectangular schedule here is within 0.53% of the actual optimum. The lower bound is 49.85% of full reading, leaving the half-work threshold unresolved at 32. For compact dense rows the partition is within 0.12% of the optimum. The first development group reached 49.82% and 48.37%, respectively, on its own full-reader denominators.

At alignment eight on the second group, rectangular groups of 4, 8 and 16 reached the threshold. For groups of 64 or 128 the lower bound alone rules it out. A change in the group size may affect device utilization more than it affects arithmetic.

All 432 settings, 864 stage results and 1,752 lower-bound evaluations were recomputed. The [289 tests](../tests/test_sequoia.py) include small exhaustive comparisons. The [driver](../experiments/sequoia_cost.py) checks the original arithmetic, positional fingerprints and intermediate reordering. These data cover two development groups with a supplied source and rival. Retrieval, the predictor, storage, moving rows, the final decoding rule and elapsed time remain outside this calculation.
