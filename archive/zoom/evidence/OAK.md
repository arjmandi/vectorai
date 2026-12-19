# Can we choose the depth of every word at every budget?

[Question and tests](../OAK.md) · [Proof](../THEORY.md#866-one-price-field-and-a-finite-choice-at-every-word) · [Two blocks](../native/oak.cpp) · [More blocks](../native/oak_more.cpp) · [Checks](../results/oak_agreement.csv) · [Times](../results/oak_time.csv)

**One sweep produced the exact values for 16,777,217 budgets on 8,388,608 simulated positions in 1.097 seconds.** This is the time to plan from known, additive integer scores. An actual reader must predict which words matter, run the chosen layers and deliver an answer. The planner cannot make those costs disappear.

## Why an exact answer can move when we zoom in

A reader can omit a word, let it influence context through six layers or keep it for all twelve. Treat six layers at one position as one unit. Suppose the first word helps early, and the second is only useful as part of the final answer.

| Position | Gain from the first six layers | Further gain from the next six | Total for twelve |
|---|---:|---:|---:|
| A | 3 | 0 | 3 |
| B | 1 | 6 | 7 |

With one unit we should buy A. With two we should give **both** to B. The best solution at the new budget drops A. A single order for making visible quotations expand can still protect every displayed word. A single order for purchasing arbitrary computations cannot always be optimal.

A uniform price gives B's two steps an average value of 3.5 per unit. It skips straight to buying both. At one unit the price interpolation predicts 3.5, the simple prefix starting with B earns 1 and the attainable optimum is 3. For two blocks we can check the best single addition from the lower endpoint and the best single removal from the upper one. One of these is always optimal. This correction avoids resolving the entire problem for each budget.

## What is guaranteed?

For $n$ positions and a fixed maximum of $b$ blocks per position, take the upper concave envelope of each position's contributions and sweep through the slopes from high to low. The area under the resulting marginal price gives the fractional bound at any work allowance. Whenever the sweep lands on an integer allocation that achieves the price bound, it has a proof of optimality. Inside a longer segment there is an optimal allocation within **$2b-1$ changed positions** of the lower endpoint. Otherwise some changes would cancel in cost and could be undone without decreasing value.

Maintaining enough candidate corrections at each price gives $O_b(n\log n)$ time and $O_b(n)$ space for the **whole curve**. The constants depend on the block count. The two-block implementation can also recover an individual schedule. Writing down a separate full schedule at every budget would itself take quadratic space. For other constraints such as two independent resource limits, or interactions between the gains at distinct words, this proof does not apply. See [the full derivation](../THEORY.md#869-a-bounded-repair-for-any-fixed-number-of-blocks) and the [related single-capacity problem](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.29/LIPIcs.ESA.2026.29.html). This experiment does not establish a priority claim.

## What did we check?

All **148,230** budgets across **8,645** exact test cases agreed with independent dynamic programming. The checks include exhaustive small signed arrays, ties, high-magnitude signed integers, increasing gains and arrays with up to 16 blocks. For the two-block cases we also verified 19,440 individual schedules, counting the two recovery variants. Integer score bounds keep intermediate products and totals within the supported types. The larger numerical runs matched wherever several implementations were feasible. A second execution reproduced the fingerprints for all sizes. At the two largest sizes there was no independent dynamic program.

## How long did it take?

Times are milliseconds for the whole curve, using compiled C++ routines on one CPU thread. Inputs are already present. The clock includes sorting, workspace allocation and constructing the output. It excludes compilation, generation of the scores and downstream neural work. A dash indicates a method that was not run. Small rows report medians across the indicated number of runs, with methods taking turns to run first. Single-run values are scale checks only.

| Positions | Blocks | Runs | Two-block routine | General routine | Dynamic program |
|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 11 | 0.0034 | 0.069 | 0.048 |
| 256 | 2 | 11 | 0.0056 | 0.156 | 0.179 |
| 1,024 | 2 | 5 | 0.056 | 0.772 | 2.836 |
| 4,096 | 2 | 3 | 0.267 | 3.717 | 45.904 |
| 4,096 | 3 | 3 | — | 9.596 | 79.174 |
| 4,096 | 4 | 3 | — | 21.974 | 120.724 |
| 65,536 | 2 | 1 | 5.877 | 83.211 | — |
| 65,536 | 3 | 1 | — | 215.398 | — |
| 65,536 | 4 | 1 | — | 484.546 | — |
| 1,048,576 | 2 | 1 | 111.157 | — | — |
| 8,388,608 | 2 | 1 | 1,097.102 | — | — |

At 4,096 positions the two-block specialization was **171.8×** as fast as the direct dynamic program. The four-block version was **5.49×** as fast. At 128 positions the direct dynamic program beat the general method at all tested depths. Even the fast two-block routine took 0.135 ms on its first 128-position run versus its 0.0034 ms median. At the largest size the scores occupied 64 MiB and the returned values occupied a further 128 MiB plus eight bytes. Those are the input and output sizes, excluding temporary memory.

## How much did exactness change?

The [separate gap check](../results/oak_gap.csv) used independent uniform integer gains from zero through 100 million. At 128 positions the price bound exceeded the optimum at 70 of 257 budgets, and buying a simple price prefix scored below it at 69. The worst relative loss was 0.5165%. At 8,388,608 positions the prefix lost at **4,193,799 of 16,777,217** budgets. Yet even its largest relative loss was just **0.0000119%**. The fractional upper bound exceeded the attainable value on 4,025,787 budgets, by at most 89.5 score units. On these long random arrays there were many nearly interchangeable choices.

The counterexample shows why an integer correction can matter. The long-array experiment shows why counting disagreements can overstate its practical importance. What matters for real text is whether the specific changed word determines the answer.
