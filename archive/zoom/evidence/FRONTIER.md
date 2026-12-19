# Can an oracle route the existing readers cheaply enough?

**Even perfect routing by batch missed the target.** On three new collections totaling 30,000 questions, a router with the answer key could select any of the 33 readers we ran. It could pick the fastest for each group of 128, knew every method's outcome and time, and could randomize. Requiring all four quality measures to stay within one point of eight full checks forced the expected cost to **at least 151.96 seconds** when rounded to two decimals. The target was **147.91 seconds**. Eliminating the cost of the numerical choice and its scoring models still required **151.11 seconds**. A new way to process individual questions or a faster reader deserves priority over more tuning of this router.

[Question](../FRONTIER.md) · [Measured workload](RECOVERY.md#live-requests-on-three-additional-collections) · [Proof](../THEORY.md#359-which-whole-readers-could-ever-meet-the-time-target) · [Numerical certificate](../output/reader-frontier.json.gz) · [Tables](../results/menu_frontier.csv)

## First make the comparison hard

The earlier two-read rule took **295.82 seconds** across the three collections. Half is 147.91. That older rule itself missed the difficult-case test. The fastest single method that cleared all four point thresholds took **270.75 seconds**, so a stronger target would be **135.38 seconds**. No real router was given the answers. These calculations are mathematical limits after observing what happened in one set of timed runs.

The ordinary test protects mean answer overlap (F1) and the chance of returning the right source. The stronger test also protects F1 when the correct passage was ranked fourth through eighth by the initial search and when ranked there by a cheap answer locator. Those two groups contain 1,244 and 480 questions, respectively. Their loss constraints use their own denominators. The pooled result has no separate quality constraint on each new collection.

| Freedom to choose | Mean and source, 1 point | All four, 1 point | Mean and source, no loss | All four, no loss |
|---|---:|---:|---:|---:|
| One mixture for the workload | 176.94 s | 233.07 s | 262.97 s | 822.55 s |
| Different mix for each collection | 176.47 s | 222.36 s | 262.18 s | 324.13 s |
| Different mix for every block | **137.85 s** | **151.96 s** | **164.15 s** | **172.31 s** |

The [first row](../results/menu_prices.csv) randomizes over complete services. Each pays its own build. For the last row we charge just the cheapest build in each collection, with free switching among indexes, zero time deciding which system to invoke, and perfect knowledge of time jitter. Fractions are in expectation. They cannot divide a method's actual time on one block. The ordinary and protected minima are different mixtures.

**The conclusion changes on the original questions.** The same calculation on the earlier SQuAD development workload reached 41.74 seconds under all four limits, below 50.72 for half the earlier reader. The three separate additional sets gave 50.90, 51.42 and 49.99 seconds, each above its corresponding target of 49.85, 48.97 and 49.09. A possible outcome for an oracle is an opportunity to investigate. It says little about whether an affordable router could identify those blocks ahead of time.

## What exactly prevents 2×?

| Change one assumption on the new collections | Best single distribution | Best block decisions |
|---|---:|---:|
| All four measures within a point | 233.07 s | 151.96 s |
| Drop only answer F1 | 222.79 | 126.06 |
| Drop only correct source | 233.07 | 151.96 |
| Drop only the late retrieval group | 233.07 | 151.96 |
| Drop only the difficult locator group | 195.51 | 141.16 |
| Remove all recorded allocation time | 232.19 | 151.11 |
| Remove all index charges | 211.64 | 131.48 |
| Halve reader time while keeping outcomes | 146.79 | 103.60 |
| Make reader time zero while keeping outcomes | 41.25 | 41.13 |

The last four rows keep the four quality measures. Allocation time sums the named prediction, decision, preselection and focus stages where they exist. It leaves the retrieval and span locator intact. A choice inside another stage is still charged. The reader column used in the sensitivity analysis is the recorded `time_reader` interval, including synchronization at its boundary. Removing the index charge is a warm-workload calculation, which cannot count as success on the cold target. Scaling the reader is hypothetical.

The active constraints are mean answer F1 and F1 on difficult locator cases. Dropping the latter cuts the best common mixture from 233.07 to 195.51. Dropping the source constraint does nothing here. Keeping a measured average alone would favor methods that fail particularly often when the locator is mistaken.

[Exact threshold on a grid](../results/menu_need.csv). If the time of every large reader could fall with *no change in its answers*, a common mixture could keep at most **50.64%** of that part of its current bill and hit 147.91 seconds. With perfect knowledge at block level the corresponding fraction is **95.79%**. The next step of 0.01 percentage point fails in both cases. This precision describes the arithmetic on one recording. Hardware repeatability is much coarser.

## Check the calculation

From the `zoom` directory, a Python interpreter with no installed packages can verify all 433 results.

```sh
python3 -S -m src.menu_bound output/reader-frontier.json.gz
```

For each quality constraint the optimizer proposes a nonnegative penalty per unit lost. Add those penalties to the bill of each method. Take the smallest adjusted bill in each group and subtract the maximum allowed total penalty. Every feasible mixture must cost at least this much. We also supply feasible probabilities achieving that cost. The [checker](../src/menu_bound.py) verifies the two amounts as exact fractions of the recorded numbers. They agree for **433 of 433** problems. The [tests](../tests/test_menu_bound.py) separately enumerate tiny examples and reject altered bounds. The file contains anonymous grouped scores, costs, weights and proof data. Recomputing the underlying labels, service runs and per-question metrics requires the original inputs.

This limit is narrow. It rules out rearranging **recorded block outcomes** at those prices. It leaves open a method that buys a different response for one question, uses a faster attention calculation, changes the batch layout or improves predictions on the same tokens. The next design should change one of those quantities.
