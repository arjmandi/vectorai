# What survived the full delivery test?

[Design](../SPRUCE-LIVE.md) · [Component costs](../results/spruce_live_matched.csv) · [Scores](../results/spruce_live_summary.csv) · [Quality and time](../results/spruce_live_limits.csv) · [Isolated replay](SPRUCE.md)

**The same two-round reader took 18.70 seconds instead of 26.48 for the same 5,400 excerpts.** This 1.42× gain came from improving the software used by every reader. The gain due to the adaptive policy itself was 1.09× against the fastest eligible fixed reader at the original quality floor. The two comparisons answer different questions.

## Identical delivery

We tested twelve services on 60 prepared books in balanced order. Each service re-encoded all 30 questions per book, ranked regions, ran the joint neural reader as requested and delivered three nested excerpts at 48, 112 and 224 words. No saved replies were used. Common loading of the book assets took [8.22 seconds](../results/spruce_live_books.csv) in total. [Device setup and warm-up](../results/spruce_live_device.csv), earlier preparation of the books and 21.42 seconds of verification were outside the timed requests.

The two adaptive readers exactly reproduced their earlier [addresses, scores, purchases, work and grades](../results/spruce_live_origin.csv) under both implementations. The two optimized paths agreed with [full evaluation of the local forecasts](../results/spruce_live_checks.csv) at 115,200 candidate locations under the replies they bought. The cost of this verification is excluded from delivery.

| Same decisions, same text | Previous | Optimized | Ratio [95% interval] |
|---|---:|---:|---:|
| Decide after each reply | 27.57 s | 19.87 s | 1.39× [1.35, 1.43] |
| Decide twice | 26.48 s | 18.70 s | 1.42× [1.37, 1.46] |
| Two rounds, operations outside neural calls | 10.47 s | 2.73 s | 3.83× [3.74, 3.93] |
| Two rounds, neural calls including preparation | 16.01 s | 15.97 s | 1.00× [0.99, 1.01] |

Both improved on all 60 books. For two rounds the largest savings came from resolving phrases and nested windows (4.38 seconds) and from the initial search (3.16 seconds). The neural calls now take 85.4% of delivery. The joint model alone spends 13.89 seconds evaluating its layers. Beating the fixed three-read service by a factor of two would require the whole service to finish in 10.17 seconds. Even free search and free text delivery would leave too much neural work.

## How much is adaptation worth?

All counts are complete marked quotations, measured on the same 5,400 views. A successful answer must contain the entire marked phrase within a single source passage. One joint read is a question paired with a selected region. A round batches the requests still active within the book.

| Optimized method | Hits | Joint reads | Joint tokens | Seconds |
|---|---:|---:|---:|---:|
| No read | 2,364 | 0 | 0 | 2.86 |
| Two per question | 2,637 | 3,600 | 557,813 | 14.78 |
| Three per question | 2,684 | 5,400 | 839,384 | 20.33 |
| Four per question | 2,705 | 7,200 | 1,120,586 | 25.81 |
| Seven per question | 2,746 | 12,600 | 1,968,338 | 41.71 |
| Decide after each reply | 2,717 | 4,367 | 679,083 | 19.87 |
| Decide twice | 2,713 | 4,665 | 726,242 | 18.70 |

The rule that decides twice spends more input than the one that decides after each reply. It needs only 274 batches instead of 517, finishing sooner.

- Both exhaustive dense references found 2,736. Allowing a 54-hit loss makes the original cutoff 2,682. The two-round rule beat three reads by 29 hits (92 repaired, 63 spoiled) and 1.09× in time [1.05, 1.12] holding that control fixed. The validation winner that decides after each reply gained 33 hits and ran 1.02× as fast [0.99, 1.06]. [Direct comparisons](../results/spruce_live_comparisons.csv)
- Requiring the same tolerance from the best fixed score raises the cutoff to 2,692. Four reads then becomes the fastest qualifying fixed count. The two-round gain rises to 1.38×. Seven reads was the cheapest passing control on validation. Its 2.23× time ratio overstates the advantage over cheaper controls that passed here.
- At the same 18.70 seconds, the best [mixture of fixed counts](../results/spruce_live_mixtures.csv) interpolates to 2,670.17 expected hits. The two-round advantage is 0.79 point [0.22, 1.32]. Matching 2,713 hits with a mixture would take 28.28 seconds. Matching only the [original quality floor](../results/spruce_live_prices.csv) takes 20.09 seconds, a 1.07× ratio. Mixtures use the observed distribution, with no access to individual question content.

Intervals use 10,000 paired whole-book resamples. Reselecting the fastest eligible control for the original cutoff widens the two-round interval to [0.78, 2.20] and leaves 117 resamples without an eligible fixed count. The quality gap against the dense reference was −0.43 point [−1.52, 0.69]. The one-point quality guarantee and reliable doubling both remain open. These are exploratory results on a repeatedly used collection.
