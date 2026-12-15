# How costly is it to optimize three screens at once?

**A stronger numerical result barely changed the reader.** The three-level solver with a smaller priced table reached its modeled tolerance on all 369 cases. Only one schedule changed from the original capped solver. No measured success changed. Compared with a simpler commitment to the largest view, the gains on human evidence were between 0.06 and 0.28 percentage points across three readers.

[Original objective](../SHEET-NEST.md) · [Preselected search](../SHEET-NEST-CHOICE.md) · [Difficult case](../NEST-REPAIR.md) · [Second solver](../NEST-PRICE.md) · [Derivation](../THEORY.md#244-which-arrival-times-remain-globally-possible) · [Commands](../REPRODUCE.md#ax-pay-for-overlapping-source-language-once)

## One arrival time per quotation

In the [first study](SHARED.md), the best current view may leave a poor future choice. For example, a very valuable group might consume all of the largest budget and leave only long passages that do not fit at the smaller sizes. Instead of committing immediately, label each quotation with its first appearance at 112, 256 or 512 words, or with never. Every allowed assignment respecting the three word limits is a nested display.

We maximize the sum of the three expected rewards. The three unconstrained rewards give an upper bound because removing the common arrival rule only enlarges the feasible region. Combining this bound with possible arrival times can discard choices. On the surviving choices a joint table accounts for all three word capacities together. In the initial study one example had too many admissible states to fit that table. It stopped after 2,047 splits, with an estimated gap of 0.01028. This was document index 82 scored with the public specialist.

Keep two limits, replace the third by a nonnegative price, and give the price of the full third allowance back to every proposed solution. The relaxed optimum is an upper bound because every feasible solution paid at most the refund. This holds separately for each possible arrival. Exclude all arrivals falling short of the best feasible solution, cycle the priced limits and try the full table again. A new search was chosen after working on that one case.

## The comparison

Repeat for the original 123 test inputs and the public, shared and lexical models. The [matched run](../results/nest_price_cost.csv) measures search after the preparatory plans were computed, before separate verification. The target is a gap of at most 0.000003 expected signed completions across the three views, calculated using numerical bounds. The table counts allocated forward **entries** separately from reverse and auxiliary tables.

| Solver | Peak forward entries | Reached tolerance | Additional seconds | With earlier 50.68 s |
|---|---:|---:|---:|---:|
| Original | 1,199,205 | 368 / 369 | 57.16 | 107.84 |
| Larger table | 32,556,160 | 369 / 369 | 61.17 | 111.85 |
| Price one limit | 1,193,562 | 369 / 369 | 54.23 | 104.92 |
| Price, smaller limit | 299,280 | 369 / 369 | 46.52 | 97.21 |

The smaller table solved the one difficult case in 0.048 seconds. The case inspired the algorithm and must be separated. Across the other 368 the time comparison was 48.27 versus 46.47 seconds, a paired 1.04× ratio [0.95, 1.18] with 5,000 document resamples. On the shared reader alone this became 0.95×. The smaller table reliably closed the remaining gap here. The data do not establish a typical speed advantage.

## The reader's outcome

At the one changed schedule eight binary location decisions differed. Predicted reward increased by 0.001406 with [no change to measured completions](../results/nest_price_marks.csv). Compare the [fully checked result](../results/nest_price_grade.csv) with the original broad-first choices below. The differences and individual 95% intervals come from the original, locked comparison. The final repairs left those human scores unchanged.

| Input | Broad first | Simultaneous | Change in points |
|---|---:|---:|---:|
| [Public](../results/nest_diff_external_test.csv) | 46.07 | 46.13 | +0.06 [−0.23, +0.35] |
| [Shared](../results/nest_diff_shared_test.csv) | 45.51 | 45.65 | +0.14 [−0.22, +0.53] |
| [Lexical](../results/nest_diff_lexical_test.csv) | 41.72 | 42.00 | +0.28 [−0.09, +0.74] |

A larger improvement on the shared reader came from changing **which** claims get credit when space is scarce. See [the complementary group test](SOLE.md).
