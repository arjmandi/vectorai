# Four times faster at the start, nearly tied after preparation

[Plan](../POOL-LIVE.md) · [30 services](../results/pool_live_summary.csv) · [Writer cost](../results/pool_live_writers.csv) · [Time by stage](../results/pool_live_components.csv) · [Paired comparisons](../results/pool_live_comparisons.csv) · [Reuse](../results/pool_live_reuse.csv) · [Limits](../results/pool_live_limits.csv)

**One pass with Bekko took 125.47 seconds to prepare 60 books and answer 1,800 questions.** The previous two-round BGE service took 501.88 seconds, a 4.00× ratio [3.85, 4.12]. Across the three lengths, the new reader recovered 165 complete phrases that the previous service missed and missed 176 of its successes. Its overall change was −0.20 percentage points [−1.11, 0.69]. This comparison supports a substantial reduction in the time to prepare a new book at similar observed quality. It cannot certify a loss below one point. Most of the saving disappears once the book is ready.

## The same service contract

Each of 30 services received 30 questions per book on 60 evaluation books. All 54,000 deliveries received new question encoding, ranking and joint reading. No service reused another's neural answers. All returned nested excerpts of 48, 112 and 224 words. We checked the delivered text against an output hash before grading and recomputed every phrase model at every region for the adaptive answers. All 16,200 adaptive requests matched their own exhaustive optimization of the available evidence. This verifies the optimization, including the treatment of unobserved evidence. The forecast itself can be wrong.

| Service | Complete at 48 | 112 | 224 | All | Joint reads | Ready, s | New, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BGE, all 32 | 669 | 947 | 1,120 | 2,736 | 57,600 | 183.57 | 657.24 |
| Original BGE, two rounds | 664 | 942 | 1,122 | 2,728 | 4,729 | 28.21 | 501.88 |
| BGE micro, passage first, two rounds | 655 | 942 | 1,096 | 2,693 | 4,963 | 27.40 | 116.28 |
| Bekko, passage first, three | 660 | 928 | 1,096 | 2,684 | 5,400 | 28.33 | 126.08 |
| Bekko, passage first, four | 664 | 937 | 1,104 | 2,705 | 7,200 | 33.68 | 131.43 |
| Bekko, passage first, seven | 673 | 949 | 1,124 | 2,746 | 12,600 | 49.59 | 147.34 |
| Bekko, passage first, two rounds | 664 | 943 | 1,106 | 2,713 | 4,665 | 26.69 | 124.43 |
| **Bekko, check after each** | **665** | **944** | **1,108** | **2,717** | **4,367** | **27.73** | **125.47** |

Times are totals for one run over the books. New includes full parsing, book indexing and neural preparation. [Common model initialization and warm-up](../results/pool_live_device.csv), checking, grading and saving the research ledger are outside delivery. Each of five writers went first on twelve books. The 30 methods were rotated inside two randomized blocks. This measures batched service on one device. The intervals reflect sampling books, without independent replications of hardware timing.

## Two different comparisons

**Once prepared**, the [validation choice](POOL-VIEWS.md) needed 27.73 seconds versus 28.33 for three fixed reads, **1.022×** [1.001, 1.465] when reselecting the fastest eligible fixed method on every resample. Holding that particular three-read comparator fixed gives [0.999, 1.046]. The adaptive method gained 88 hits and lost 55 for a difference of +0.61 points [0.04, 1.19]. Against the exhaustive reader its 19 fewer hits were −0.35 points [−1.46, 0.78]. It cleared the one-point criterion on 8,739 of 10,000 resampled book sets. Three reads cleared it on only 5,385, which helps explain the asymmetric speed interval after reselection.

The two-round Bekko variant was faster than the validation choice despite paying for 726,242 input tokens versus 679,083. Its 274 batches took less time to issue than 517 smaller batches. It scored 2,713 and had a 1.062× ready advantage [1.041, 1.519] over the fastest qualifying fixed method. It was a specified comparison. Selecting it now would use evaluation results.

**Including preparation**, the old BGE writer used 465.42 seconds for vectors. The one-pass Bekko writer used 89.49. Add 8.25 seconds of shared book preparation to each. Even with this improvement the adaptive advantage over three fixed reads using the same new memory was only **1.005×** [0.919, 1.186] with reselection. At the stricter floor of 2,692 hits, requiring closeness to the best fixed score as well, the primary speed ratio was 1.215× ready and 1.018× new. The [chosen control](../results/pool_live_winners.csv) changed with the price and the threshold. No adaptive service achieved the requested doubling against the fastest qualifying fixed service.

## Can heavy reuse change the conclusion?

For $b$ batches of 30 requests per book, hold the measured mean batch cost and quality fixed. Against the older two-round service the ratio is
$$
   \frac{473.671 + 28.212 b}{97.743 + 27.731 b}.
$$
At 10 batches it is 2.015×, at 11 it is 1.946×. As reuse grows it tends to 1.017×. The first ten batches here mean up to 300 questions per book. Only the first batch was measured. Further batches use a cost projection. A [linear inequality for every competitor](../THEORY.md#828-all-possible-reuse-counts-in-a-single-interval) proves there is **no** positive integer batch count giving the primary method a doubling against the fastest qualifying fixed service under this cost model. Even allowing continuous counts, zero of 10,000 book resamples gave a qualifying doubling for any amount of reuse.

## What moved when the device saw different batches?

The [audit](../results/pool_live_origin.csv) first assumed that fresh requests would stop at exactly the same count as the offline replay. It caught an invalid assumption. Computing joint replies in different half-precision batches can change the stopping point. We kept the measured deliveries and grading intact. The corrected report verifies the exact order, rounds, per-region input length and number of calls for every purchase against the original lists. A fresh adaptive stopping decision may differ. The identically batched original BGE services and all fixed counts must agree on purchases. All 300 newly written memories [matched the prior vectors](../results/pool_live_memories.csv).

Across 54,000 requests, 26 had a different count, adding 18 calls and removing 18. Across all methods, 106 requests changed some displayed words, gaining 10 and losing 15 previously scored matches. For the primary method three counts changed, with one extra call and two fewer. Two excerpts moved. Their grades stayed the same. All quoted costs in this report use the live decisions.
