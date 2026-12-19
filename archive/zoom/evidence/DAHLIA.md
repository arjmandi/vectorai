# Can the four marked passages ever fit?

[Plan](../DAHLIA.md) · [Reader eligibility](../DAHLIA-SCOPE.md) · [All 1,953 requests](../results/dahlia_cases.csv) · [Implementation](../src/dahlia.py) · [Proof](../THEORY.md#918-the-exact-price-of-retaining-earlier-evidence)

**Even a reader with the answer key could show all four paragraphs in only 16 of 509 cases at 224 words.** At 48 or 112 words no question could be complete. A better retriever cannot fix those counts. The shortest mapped set required 173 words. The median was 498, and a tenth required more than about 975. These limits apply to **whole paragraphs**. Some questions could be answered from much shorter exact quotations.

This is a retrospective, within-title diagnostic of NovelHopQA on reconstructed book editions. We kept [every frozen ranking](../results/reciprocal_display.csv), counted actual source words and used the marked addresses **only for evaluation**. The first three numerical columns below are upper bounds. The last two are actual display choices.

| Word limit | In the book | In the best single 512-place list | In the union of 14 lists | Best simple packing | Best earlier priced view |
|---:|---:|---:|---:|---:|---:|
| 48 | 0 | 0 | 0 | 0 | — |
| 112 | 0 | 0 | 0 | 0 | — |
| 224 | 16 | 13 | 15 | 0 | — |
| 512 | 258 | 211 | 236 | 2 | 5 |
| 1,024 | 454 | 374 | 411 | 10 | 18 |
| 1,536 | 487 | 400 | 442 | 17 | — |
| 4,096 | 495 | 406 | 448 | 53 | 71 |

Every row has the same 509 requests, including 14 missing at least one source alignment. Each best single method is selected over all questions at that width. The union is an optimistic bound with more candidates. The [earlier priced displays](../results/dahlia_priced.csv) select from their original pools, which can include addresses outside the top 512 by raw score. The two actual policies also have different earlier caps. Their difference does not isolate a causal price effect.

## Is retaining earlier words the problem?

For this objective on these data, **no**. Each address can satisfy one or several marks and a mark can have alternative locations. For every request we minimized the cost of each union of marks, then searched for a sequence whose prefixes reached as many marks as possible at every cap. A single sequence matched every independent optimum at the three requested widths and even at all seven widths, on all 1,953 questions. This is possible here, not a theorem about all books. [An explicit two-mark counterexample](../tests/test_dahlia.py) shows that the price of nesting can be positive.

On the 509 four-source questions the best possible *fraction* of whole marks shown increased from 10.17% to 29.96% to 52.70%. The best fixed order with common packing at depth 512 recovered 3.39%, 7.51% and 15.72%. The gaps are 6.78 [5.12, 8.28], 22.45 [20.39, 24.38] and 36.98 [34.32, 39.29] percentage points, respectively. These intervals describe unused capacity. A reader must demonstrate any improvement without access to the labels.

## Why some earlier reports give different numbers

| Panel | Questions | All locations available | Interpretation |
|---|---:|---:|---|
| All questions | 1,953 | 1,919 | Includes the duplicate edition |
| Earlier primary panel | 1,861 | 1,861 | Mapped questions in 19 distinct works |
| All four-source questions | 509 | 495 | Used in the table above |
| Four sources on distinct works | 493 | 480 | Excludes the duplicate edition |
| Earlier primary four-source panel | 480 | 480 | Mapped and deduplicated |
| [CUBE reader experiment](CUBE.md) | 464 | 464 | Four distinct, unambiguous addresses and a nonempty answer |

Even with only the 464 CUBE admissions, the maxima were 0, 0 and 16 complete sets. The [distribution table](../results/dahlia_distribution.csv) and [width table](../results/dahlia_ceilings.csv) keep each denominator visible. A threshold of 30 words per paragraph changed no whole-book upper bound at these caps.

## What changes at a large budget?

At 4,096 words the earlier priced display from the paid reader gave 71 of 509 successes (13.95%). With its own 512 addresses, **279** were feasible. That list therefore left 216 mapped questions with at least one address outside it, and its displayed choice missed 208 of the 279 feasible questions. Another single list could accommodate 406, yet the best of the raw-order packing rules showed only 53. Combining lists provides further room. The 448 union ceiling exceeds the best single 406 by 8.25 points [5.36, 10.75].

These are different obstacles at different scales. On the small views, develop a reader that finds the decisive sentence or quote and retains its qualifications. Keep reporting the whole-paragraph criterion. On the large view, identify which *combination* of locations supports the answer, then protect against a worse answer when the last location appears. [Supplying the correct four](CUBE.md) by itself did not solve that second problem.

All [1,120 contrasts](../results/dahlia_gaps.csv) use 10,000 paired draws of the 19 underlying works with each edition kept in its group, weighting by the number of questions and reselecting the best observed order in every draw. Full [loss accounting by list and depth](../results/dahlia_ledger.csv) partitions missing alignment, insufficient book width, absent list locations, excess length within a list and choice from a feasible list. [Address audit](../results/dahlia_checks.csv) · [Reproduction](../REPRODUCE.md#kx-account-for-the-loss-of-whole-paragraphs).
