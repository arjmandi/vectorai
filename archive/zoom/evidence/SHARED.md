# Can seventeen statements share one expandable explanation?

**Yes, with a small gain over a direct planner and an important exception.** The joint rule improved the proportion of correct verdicts with complete evidence from 44.36% to 45.51%. That advantage came from statements whose evidence helped multiple answers. It disappeared and reversed when statements needed evidence reserved to them alone. See the [subgroup audit and repair](SOLE.md).

[Original task](../SHARED-EVIDENCE.md) · [Frozen choices](../SHEET-CHOICE.md) · [Proofs](../THEORY.md#236-one-display-many-questions-and-shared-word-costs) · [Reproduction](../REPRODUCE.md#ax-pay-for-overlapping-source-language-once)

## The single screen

Use the [shared reader](CLAUSES.md) and 17 known ContractNLI statements. One display of 112 words grows to 256 and then 512 words. Keep all earlier quotations. Show intact original segments in their original order. Give a point for each statement with the correct verdict and every marked span in view. Evaluate over 1,188 mentioned statements in 123 test documents. The verdict itself can use the full text. The display is for inspection. No inference here establishes that a reader could reach the same verdict from the excerpt alone.

The aggregate test evidence uses 86,130 words counted separately for each statement, 60,639 counted once for each source position. The **direct** competitor chosen on the 61 development documents first optimizes the allocation among separate statements, merges the selected span sets, then refills the space it saved. The **joint** approach charges one cost for each location throughout. For each statement it uses the predicted probability of a correct mention times the probability of including all marks given a nonempty requirement. Linearity of expectation allows adding these credits without independence between statements. The forecast still assumes that the law given a correct mention is the fitted nonempty law. The linked version allows adjacent spans within an answer to depend on each other.

## What must be solved

The last omitted mark gives a known restart point for each statement's probability (§213). Sums of weighted log probabilities over all statements can then be optimized along **one** path of excluded positions. Actual success probabilities are exponential in those log scores. A tangent underestimates this reward, so an improved tangent solution can give a better feasible display. A chord bounds it from above. Optimize the chord, use the result to rule out individual quotation decisions and subdivide unresolved regions. The principal comparison commits first to 512 words. The two shorter levels inherit its exclusions. [Planning all levels together](NEST.md) tests what the commitment costs.

| [Planner](../results/sheet_shared_test.csv) | 112 words | 256 | 512 | Mean |
|---|---:|---:|---:|---:|
| Add predicted individual marks | 18.52 | 39.31 | 63.22 | 40.35 |
| Optimize split, merge and refill | 23.15 | 43.60 | 66.33 | 44.36 |
| Joint, independent markers | 24.24 | 44.70 | 67.26 | 45.40 |
| **Joint, linked markers** | **23.91** | **45.03** | **67.59** | **45.51** |
| With reference locations, fixed verdicts | 31.57 | 55.98 | 75.84 | 54.46 |

The [ceiling](../results/sheet_ceiling_shared_test.csv) knows the true evidence and may choose separately at each cap. Ignoring the verdict constraint its mean is 63.75%. For the joint rule above, all sources were visible on 51.37% of mentioned statements. The 512-word display contained 42,254 distinct marked words across the documents. Crediting a word for each statement it helps gives 63,207 incidences. Unmarked words also consume the budget.

The [adjusted paired intervals](../results/sheet_diff_shared_test.csv) use 5,000 document draws. The joint rule gained 1.15 points [+0.01, +2.32] over the split control, with positive estimates at each level. All three individual intervals included zero. Removing dependence lost just 0.11 points [−0.36, +0.59]. The simultaneous claim about dependency fails. With independent reselection at each level the linked model gave 45.85% and could withdraw text. A single price per word gave 42.31%, averaging 249 words against 289 under the hard budgets. A greedy fill using the price ordering reached 44.58%. These are diagnostic variants on the same estimates.

## Is the bottleneck numerical?

The [main solver](../results/sheet_search_shared_test.csv) bounded the gap in the modeled objective at every one of the 369 successive decisions to below one millionth, conditional on preceding commitments. It used 5.73 seconds for search, excluding forecasts and constructing the underlying tables. Reducing the node limit to 21 closed only 340 bounds and took 3.83 seconds. The score was 45.48%. Removing screening closed 325 at its separate cap of 101 nodes, taking 7.40 seconds for 45.51%. A single linear step reached 44.87%. The [continuous price schedule](../results/sheet_cost_shared_test.csv) met its own price tolerance on 123 documents, taking 1.89 seconds with a median 40 and maximum 318 projection iterations. All of these costs are for planners. The [live reader comparison](CLEAN.md) charges for tokenization, modeling and delivery.
