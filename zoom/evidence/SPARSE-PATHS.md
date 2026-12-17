# Thirty-three reading budgets, one local solution at a time

[Local proof](../THEORY.md#816-a-local-calculation-for-every-reading-budget) · [Numerical comparison](../results/sparse_paths.csv) · [Earlier reader](DEFER.md)

A reader can buy zero, one or as many as 32 new observations for a question. Does every possible budget require starting over? With the previous scores, the new computation matched every view address and every individual credit across **59,400 choices** for 1,800 questions on 60 books. This is a way to evaluate a whole range of alternatives offline.

Imagine two groups of clues separated by a chapter. A 224-word quotation cannot use both. We can compute each group's best three nested views independently and take the better result. When a new observation concerns one group, the other answer remains valid. With nearby groups the same approach works even when they overlap. For each region list the positions where the largest display could touch it. Form every maximal group with a common possible position. There are at most 32 such groups here. Allow the local calculation to choose any views using its group's predictions. All contributions are nonnegative. Every local optimum is a lower bound and at least one group contains all of the global winner's contributions.

| Calculation | Count |
|---|---:|
| Maximal groups across 1,800 questions | 38,864 |
| Distinct group and purchase combinations | 118,095 |
| Combinations requiring a solution | 18,593 |
| Forecasts needed if every location is expanded again at every budget | 1,900,800 |
| Forecasts requested by the earlier delayed calculation run independently | 247,759 |
| Distinct forecasts among those earlier calculations after sharing | **17,057** |
| Distinct forecasts requested by the local calculation | **19,885** |

An upper bound on the contribution of any group allows us to skip the combinations that cannot win. Under [these conditions](../THEORY.md#817-one-change-per-local-observation), changing one response affects only groups containing that region. Across every prefix, a group of four regions has just five different observed subsets. For ties we retain the earliest position at the widest level first.

The strongest accounting makes a difference. Keeping the earlier delayed method and remembering all distinct forecasts needs 2,828 fewer detailed estimates than our local rule. The new method took 1.88 seconds to recover the entire numerical path from stored predictions, excluding the cost of obtaining those predictions. We have no paired service-time advantage for this calculation. Its value is that many possible reading budgets can be checked with one exact calculation, including unseen intermediate budgets. A live reader still pays for every new joint call and must decide to make that call before seeing its result.
