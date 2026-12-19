# Check what could change the winner

[Plan](../ZINNIA.md) · [Earlier experiment](CROCUS.md) · [Proof](../THEORY.md#937-all-possible-screen-grades-after-an-arbitrary-check) · [Controls](../CROCUS-ORDERS.md)

**The most useful question was often whether either reader's unique excerpts contained a complete match.** If the reply is no, their scores agree even when nobody knows whether a common excerpt is correct. Conversely a yes on an intersecting excerpt can prove both scores equal to one. The method repeats this decision after each paid reply.

These are ideal observations about **which reader had the stronger supporting quotations**. The answers to the original questions are still a separate test. We reused the same 60 books and all 1,800 requests. This is exploratory.

## The main comparison

| Criterion | Earlier best | Only one departure from the screen rule | Without intersections | Full menu | Hindsight minimum |
|---|---:|---:|---:|---:|---:|
| Calls | 4,341 | 3,594 | 3,476 | **3,383** | 2,341 |
| Loaded words | 317,250 | 346,330 | 316,577 | **313,174** | 179,946 |
| Words plus 64 per call | 732,492 | 615,451 | 584,988 | **578,064** | 330,927 |

These rows use different policies. Minimizing calls actually loaded 382,469 words. Minimizing words took 6,101 calls. At the combined price the reader used 3,854 calls and loaded 331,408 words. Even within a call, overlapping pieces remain separate for matching. Charging their lengths separately would add another 5,522 words in the last row.

Against the best earlier policy, the new reader saved 0.532 calls [0.486, 0.581], 2.26 words [−0.58, 5.11] and 85.79 combined units [77.87, 91.29] per question. The largest gains came from checking the differences. With only individual pieces and intersections, 4,054 calls were still needed. With pieces and differences that fell to 3,476.

**Allow every challenger to compete.** With the strongest of 783 alternatives selected anew within each of 10,000 whole-book draws, the savings were 0.052 calls [0.031, 0.072], 1.89 words [−0.58, 3.10] and 3.85 combined units [0.59, 7.12] per question. Only the call reduction survived adjustment across all three prices. The simultaneous lower limit for the combined price was slightly negative at −0.006. In the comparison with independent displays the method actually cost more words and combined units than the respective best alternatives.

## A decision about further work

The minimum bill can be computed exactly after learning the actual occurrences. Even twice each minimum exceeds the corresponding bill **without intersections**. Therefore the proposed twofold saving cannot be obtained on this instrument by any strategy that asks such questions and must always be correct. It makes sense to change what the reader learns from a computation or which computation the service needs. Simply improving this search cannot settle the service goal.

Calculations agreed with a separate enumeration on 13,280 small cases, 53,120 histories, 189,369 candidate questions and 378,738 branches. There were 5,053 histories with no surviving forecast weight. For all five book comparisons the new six-screen implementation reproduced its predecessor and every stop gave the exact required result. The primary study spent 1.14 seconds assembling the forecast locations. Separate calls, words and combined optimizations and their simulated replies took 1.11, 1.50 and 1.12 seconds respectively under concurrent load. Each had its own planner. These are diagnostic costs only.

[Checks](../results/zinnia_exact.csv) · [All five comparisons](../results/zinnia_summary.csv) · [Paired uncertainty](../results/zinnia_paired.csv) · [Per-book costs](../results/zinnia_books.csv) · [Times](../results/zinnia_times.csv)
