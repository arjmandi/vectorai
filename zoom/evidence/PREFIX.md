# Can shrinking the story alone halve inference work?

**No, for the current model and this collection, when work is measured in dense multiply-adds.** The answer for elapsed time needs a hardware experiment. This calculation rules out an explanation of a possible timing gain that credits reduced arithmetic alone.

- [Story reader](../FOLIO.md) · [Derivation](../THEORY.md#573-how-much-work-survives-a-perfect-prefix-reduction) · [Exact counts](../results/folio_limit.csv) · [Code](../experiments/folio_limit.py)
- The 86 evaluation stories have 1,552 questions and 132,483 new tokens. Weighting each story by the amount of fresh text gives a prefix length of 6,575. The longest prefix has 8,421 tokens.
- The model's dense projections on a single new token cost as much as attention to another **12,320 prefix positions** at that layer. Compression of the prefix leaves those projections intact.

| Kept positions per head | Full work divided by compact work | Largest common depth compatible with 2× |
|---:|---:|---:|
| 0, even removing the story | 1.5302–1.5311 | 27 of 36 |
| 120 | 1.5155–1.5164 | 27 |
| 216 | 1.5040–1.5048 | 27 |
| 408 | 1.4815–1.4822 | 26 |
| 1,024 | 1.4135–1.4141 | 25 |
| 2,048 | 1.3133–1.3137 | 23 |

The small intervals come from using only the already released totals, maxima and counts of suffix lengths per story. They cover every compatible distribution of lengths under those constraints. They are **not confidence intervals**. We inspected no marks, choices or question text. Exhaustive checks cover every sequence of one through six lengths from one through six and an independent arithmetic example. The last column assumes the same shortened depth for all requests, exactly one output projection, free routing and no quality requirement. It says nothing about whether an earlier exit would be useful.

At 216 entries the dense work for the 1,552 requests lies between 492.14 and 492.95 trillion multiply-adds, compared with 740.59 to 741.39 trillion for the full cache. We exclude writing, elementary nonlinearities, memory traffic, softmax and all new overhead. Both methods have a ready prefix. A larger reduction could come from skipping model layers, using a cheaper query reader, reducing memory transfers or moving to longer books. A memory traffic improvement is a valid gain if a timed comparison confirms it. It is also possible to do less arithmetic and run more slowly.
