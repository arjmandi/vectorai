# Can every screen earn its space?

**On 857 of 919 long extracts the best windows at all widths cannot coexist.** Requiring every new window to contain the previous one costs 0.18 points of average match contribution even with the actual reference. A learned path rule gained 0.48 points over whole-summary training. It tied an equally informed direct interval predictor. Detecting these two different limits tells us where to look for further progress.

[Data and forecast](SUBVIEW.md) · [Study](../SUBVIEW-ROUTE.md) · [Fixed controls](../SUBVIEW-ROUTE-CONTROLS.md) · [Proof, §269](../THEORY.md#269-a-credit-surface-is-useful-only-when-its-errors-change-choices)

## One final offer, many ways to reach it

Take a proposed answer summary selected by the earlier direct reader, the same offer for every method. Its words are in source order but can be taken from separated passages. An eight-word block may span the gap between two quotations. At the first screen show one block, then add a block on either side at each step until the final offer is reached. The last block can be shorter. The target stays fixed. This is different from selecting three distinct summaries in the preceding experiment.

The score is the mean of twice the ordered matches divided by the combined length of the *whole offer* and its reference. Give each nonempty intermediate width equal weight and average the result per paper. The final screen is fixed and receives no credit in this metric. At most one block means there is no intermediate screen. This removes 66 of 919 offers on the short task only. The [eligibility file](../results/route_sizes_remaining.csv) covers all proposals in this follow-up. Complete reference scores enter only diagnostics and grading.

Given every predicted interval value, the highest total ending at an interval equals that value plus the larger of the two totals for removing either end. Every possible penultimate display is considered. This [quadratic program over intervals](../src/route.py) reconstructs an exact route for those predictions. Applying it with the true scores and comparing with the independent best per width reveals when retaining earlier material is costly.

| Budget of final offer | Papers with intermediate steps | Incompatible best views | Best nested, with key | Free choice, with key |
|---|---:|---:|---:|---:|
| 48 words | 853 | 4 | 23.17 | 23.18 |
| 112 words | 919 | 601 | 22.16 | 22.31 |
| 224 words | 919 | 857 | 18.09 | 18.27 |

Incompatibility means that even after accounting for ties, no single nested order is optimal at all widths. It is common on long extracts, yet the gap in the average can be small. The 1,044 previously seen long offers had 975 such cases and an average gap of 0.18 points.

## What helps on previously ungraded papers?

We used the paired network trained on path measurements from the [interval study](SUBVIEW.md). The direct interval reader also saw the full grid of training targets, with a different head receiving both endpoint and pooled internal observations. It has 55,042 trainable parameters compared with 53,132 for the field model. Both used the same two initial seeds and twelve epochs. All choices, including the primary comparisons, were fixed while the 919 reports were being prepared, with earlier panels already in use.

| Method | Medium contribution | Long contribution | Long advantage of paths with adjusted interval |
|---|---:|---:|---:|
| Network trained on whole offers | 20.26 | 16.01 | +0.48 [0.32, 0.63] |
| Allocate by singleton score | 20.27 | 16.19 | +0.30 [0.17, 0.41] |
| Average both endpoint credits | 20.43 | 16.14 | +0.35 [0.22, 0.47] |
| Direct internal scores | 20.49 | 16.46 | +0.03 [−0.07, 0.13] |
| **Learned paths** | **20.60** | **16.49** | Reference for this comparison |

[Scores](../results/route_summary_remaining.csv) · [Paired paper intervals](../results/route_diff_remaining.csv) · [All training runs](../results/route_fit.csv). We adjusted for eight tests over the medium and long tasks. Six lower bounds were positive. The contrast against direct internal supervision at the medium length was +0.11 [−0.03, +0.26]. Learning what can happen inside the display has better support here than privileging one particular response equation.

**A separate benefit of structure.** The direct head's long-interval prediction error averaged 2.10 points, compared with 2.11 for the field. But 53.86% of the direct head's long offers had at least one drop when extending the window, affecting 0.61% of tested immediate extensions. For the learned path construction there were zero. This is a built-in property of the score, not a proof of factual consistency. The lexical control scored 15.98 points and opening from the start 15.88. [Mechanical comparisons](../results/route_summary_error_remaining.csv).

**Cost.** Training the two direct models took 534.3 seconds. On the new 919 papers collecting common observations cost 11.40 seconds, the direct head 2.13 and the prior model step 2.89. The planning call across the menu took 0.85 seconds. These are additions after creating the earlier set of candidates. [Raw timers](../results/route_read_remaining.csv).

## A qualification must survive at every stop

An offer can pass a final check for preserving a qualification while one of its early screens hides it. In the 919 long offers **47.33%** had at least one such violation using the previous method. About 8.76% of their intermediate screens were affected. We allowed a view to wait at the current size while the budget increases. At each step enforce the same predeclared implications used on the final proposal. These protect a finite list of relationships. A text can still be misleading.

For a proposed interval repeatedly peel an invalid exposed prefix or suffix. The largest admissible interior interval remains. The [proof](../THEORY.md#270-a-closed-display-can-be-prepared-before-expanding-it) shows why the map preserves nesting. With monotone predicted rewards, repair every possible interval before selecting the schedule. A general, slower algorithm handles predictions which can decrease. We checked their agreement where both apply.

| Long-display rule | Mean words | Mean contribution | At least one violation | Empty screens |
|---|---:|---:|---:|---:|
| Initial path expansion | 101.67 | 16.49 | 47.33% | 0% |
| Repair the choices after planning | 100.41 | 16.31 | 0% | 0.56% |
| Plan with protected terms together | 101.07 | **16.39** | 0% | 0.03% |
| Direct scores with protection | 100.94 | 16.36 | 0% | 0.02% |
| Also forbid any partial quotation on the eight-word grid | 39.35 | 7.36 | 0% | **34.65%** |

The fast protected calculation took **0.228 seconds versus 1.940** for the general version across the 919 long offers. That 8.50× numerical advantage requires a monotone outcome model. Running the restricted method on the direct scores would change the comparison on 107 long offers. The direct comparator keeps its general calculation. There is also a much cheaper repair-only method. The remedy for the other remaining problem is to let whole quotations enter as soon as they fit at their [actual boundaries](QUOTES.md).

[Protection plan](../SUBVIEW-CLOSURE.md) · [Measured qualities](../results/closure_summary_remaining.csv) · [Times and discrepancies](../results/closure_cost_remaining.csv) · [Exhaustive tests](../tests/test_route_close.py)
