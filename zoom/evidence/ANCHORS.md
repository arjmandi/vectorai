# Can we compile every price of an explanation?

**For a particular evidence law, yes.** The planner can record a sequence of changes rather than every possible excerpt separately. A price menu can nevertheless skip the display needed at a hard word budget. This is a distinction between the requested objective and the accuracy of the solver.

[Initial design](../ANCHORS.md) · [Display alternatives](../ANCHORS-VIEWS.md) · [Derivation](../THEORY.md#223-price-a-joint-explanation-using-its-missing-positions) · [Larger test](MILLION.md) · [Commands](../REPRODUCE.md#ay-a-million-positions-without-a-neural-download)

## Where a hidden span helps

Use the fitted two-state chain from [the one-question reader](CLAUSES.md). For a display $A$ let $F(A)$ be the chance of no required text outside $A$. Every hidden position must be unmarked. Given this condition, the chain at that point starts again with a known state. Thus $\log F$ is a sum over gaps between hidden positions. With nonnegative dependence we can solve a linear word price for the log objective with a stack of lines. Solving on shrinking unresolved intervals gives a nested schedule at all prices.

For a positive power $\gamma$, the displays that win for $F(A)^\gamma$ minus a linear word cost are among the log winners. An increasing convex transform of the log curve has a supporting tangent at the optimum. Any other point beating the transformed winner's tangent after subtracting the price would also beat that winner. The [full proof](../THEORY.md#226-a-single-schedule-supports-probability-log-probability-and-intermediate-powers) handles ties and the order of the solutions. Changing the power keeps the objective's order at one hard word cap. It can change which answers any price will buy.

## Agreement on actual decisions

Across 2,091 statement requests the [compiled schedule](../results/anchor_shared_test_work.csv) matched the slow price reference at 164,265 recorded costs, including the extremes. No changed locations at those costs or at the requested 48, 112 and 224 words. We checked both sets of prices. The maximum measured objective loss was $1.67\cdot10^{-15}$. These results compare **price methods** to each other.

| [Operation on all requests](../results/anchor_shared_test_seconds.csv) | Seconds |
|---|---:|
| Solve all hard limits, then take the price envelope | 20.820 |
| Compile log releases | 0.084 |
| Convert to the probability schedule | 0.020 |
| Materialize the three price-based views | 0.028 |
| Direct hard answer at 48 words only | 0.101 |
| Direct hard answers at all three caps, no nesting | 0.260 |

The 200-fold stage comparison is between producing two complete schedules, including the log compilation and conversion for the fast one. The cost of the original neural reading is separate. A single requested view by direct optimization is already about as fast as compilation.

## Can someone read what the schedule produces?

For each hard budget take the largest price-supported display that fits. Average equally over the three budgets on mentioned cases. The last two controls allow filling spaces between price releases or using hard optima in descending order. They may show sets unsupported at any single price.

| [Rule](../results/anchor_shared_test.csv) | Mean words | Empty screens | Correct verdict plus all evidence |
|---|---:|---:|---:|
| Probability to the fourth power | 86.64 | 35.94% | 46.27% |
| Probability | 98.41 | 22.08% | 53.09% |
| Square root of probability | 101.41 | 16.89% | 54.32% |
| Log probability | 105.56 | 10.30% | 55.42% |
| Fill in descending budget order | 125.19 | 0.08% | 56.23% |
| Hard optimum, broad view first | 125.07 | 0.17% | 56.65% |

A price slider is useful for exploring the document between requests. A system that promises an answer under an exact limit should solve the constrained problem, or indicate how much credit could have been missed. [Certificates per cap](../results/anchor_shared_test_certificates.csv) separate the actual fitted loss from two possible bounds. Estimated loss under this model is distinct from human evidence quality.
