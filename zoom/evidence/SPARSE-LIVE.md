# Is the quicker writer good enough?

[Writer](SPARSE-WRITE.md) · [Plan for these requests](../SPARSE-LIVE.md) · [Sealed deliveries](../SPARSE-LIVE-DELIVERIES.sha256) · [Results](../results/sparse_live_summary.csv) · [Changed views](../results/sparse_live_origin.csv) · [Rebuild](../REPRODUCE.md#je-rebuild-dense-memory-on-the-device-and-deliver-fresh-quotations)

**Yes. The two-round reader preserved quality with the faster book encoder.** It returned a complete supporting phrase in 2,728 of 5,400 views, eight fewer than the new exhaustive reader. It took **28.08 seconds** for 1,800 questions on 60 prepared books. The fastest qualifying fixed reader took **34.99 seconds** and delivered 43 fewer hits. Our target was 17.49 seconds. The method is useful on these books but did not halve the time.

## Actual delivered words

All methods took the same unmarked source and 30 questions per book. Each answered in its own calls with no shared query predictions. A hit is an entire phrase shown at one of the three nested widths. All had to keep the previous words. The exhaustive comparisons below use the same new delayed expansion and the same cap on revised scores. The earlier, slower exhaustive service expanded everything eagerly. The cost to prepare a book for these 30 questions is charged to each method separately in the last column.

| Search and policy | 48 | 112 | 224 | Total | Prepared, s | With preparation, s |
|---|---:|---:|---:|---:|---:|---:|
| Dense, all 32 | 669 | 947 | 1,120 | 2,736 | 182.84 | 662.44 |
| Dense, one round | 662 | 940 | 1,111 | 2,713 | 32.29 | 511.89 |
| **Dense, two rounds** | **664** | **942** | **1,122** | **2,728** | **28.08** | **507.68** |
| Dense, after every read | 658 | 937 | 1,117 | 2,712 | 29.61 | 509.20 |
| Dense, three | 640 | 919 | 1,092 | 2,651 | 29.76 | 509.36 |
| Dense, four | 654 | 928 | 1,103 | 2,685 | 34.99 | 514.59 |
| Dense, five | 656 | 936 | 1,112 | 2,704 | 40.37 | 519.97 |
| Dense, six | 661 | 938 | 1,117 | 2,716 | 45.56 | 525.16 |
| Product, chosen one round | 618 | 890 | 1,043 | 2,551 | 34.67 | 47.78 |
| Product, eight | 619 | 890 | 1,049 | 2,558 | 54.01 | 67.12 |
| Pair, chosen one round | 640 | 897 | 1,055 | 2,592 | 40.17 | 53.29 |
| Pair, all 32 | 646 | 901 | 1,066 | 2,613 | 180.58 | 193.69 |

The accelerated writer passed its downstream test. The gap between two rounds and exhaustive reading was −0.15 percentage points [−0.85, +0.52]. Against fixed four, two rounds gained 88 matches and lost 45, a difference of +0.80 points [+0.20, +1.39]. Each of these comparisons pairs the same book and questions. A view can be a hit at multiple widths. No free-form answer or user-perceived summary quality entered the score.

## Why the time advantage depends on the comparison

Two rounds were 6.51× as fast as all 32 on prepared books. The comparison with a particular four-read method was 1.246× [1.217, 1.277]. Repeating the choice of fastest eligible fixed method in every paired resample gave a wider interval of **[1.058, 1.609]**. The four-read method passed the sample criterion by three hits. In 5,103 of 10,000 resamples it was still the fastest eligible fixed method. In another 3,742 samples the best qualifying count was five. The two-round method qualified in 9,916 samples. A warm doubling and acceptable quality occurred together in only 14 of them.

With preparation included the point advantage over the fastest qualifying fixed method was **1.014×**. In 465 resamples a cheaper word-based method qualified and won on time, pulling the lower percentile bound down to 0.381. The point interval against four reads alone is narrower at [1.011, 1.017]. Failing to reselect alternatives would hide this sensitivity. See [eligibility](../results/sparse_live_winners.csv), [the threshold decisions](../results/sparse_live_limits.csv) and [all paired comparisons](../results/sparse_live_comparisons.csv).

## Where a second can be saved

The [costs by component](../results/sparse_live_components.csv) for the two-round reader include 1.71 seconds for the question encoder, 4.14 for search, 15.66 for issuing and obtaining the neural replies, 0.47 for scoring and deciding, 6.08 for finding the best nested windows and 0.02 to extract and pack the actual text. The 4,729 neural reads used 737,151 input tokens and 281 batches. Four fixed observations per question used 7,200 reads and 333 batches.

A doubling requires removing at least **10.59 seconds**. Removing all question embedding and search would still leave over 22 seconds. The common book preparation cost is 479.60 seconds, of which 466.48 belongs to the accelerated contextual writer. A reader retaining that setup cannot halve the cost of the first batch even with free question processing. Reuse alone approaches a ratio of 1.246. These bounds hold at the observed average request mix. Accelerating a step available to all competitors requires measuring those competitors again.

If we disregard quality, the word-only one-round pair method pays 13.11 seconds to get the 60 books ready, then 40.17 per 1,800 requests. Under a stationary mix that becomes slower than two dense rounds after 38.6 such batches, around 1,158 questions per book. It falls short by 90 hits, so that crossover is diagnostic. There is no acceptable cheap writer among the four sparse methods tested.

## Precision, space and verification

- The change of writer modified 1,684 of 57,600 ranked slots on 449 questions. On 91 the set itself changed. Only one first location changed. For the two-round method, four requests moved at least one display and ten of the 5,400 starts moved. Three new matches and no losses changed 2,725 to 2,728. For four reads, four gains and three losses produced one net gain. No mathematical guarantee of stability follows from a small mean cosine change.
- The 60 books require 44.60 MB of text, 67.38 MB of lexical arrays and encoded terms, 65.31 MB of coordinate arrays, 314.41 MB of phrase geometry and 91.15 MB of dense vectors in the current layout. These are decimal payload sizes. They exclude Python object overhead, shared model weights and temporary memory. The phrase index is larger than all the contextual vectors. Saving only those vectors leaves most of the supporting index in place. The measured 0.117 seconds to open and verify the stored vectors and the [writer's local saving time](../results/sparse_write.csv) are separate from in-memory preparation.
- All 720 service calls were balanced by book and method order on one machine. The GPU had no concurrent model run. Small CPU tests, including a static-embedding training-book check, and development work occurred during the timing period. Machine variation can affect these single observations. Startup and warmup on the first fitting book are [reported separately](../results/sparse_live_device.csv).
- The [independent full expansions](../results/sparse_live_checks.csv) on the three designated methods agreed on all scores and positions for 5,400 decisions. Verification replayed the hashes of all outputs and checked [10,934 distinct physical displays](../results/sparse_live_screens.csv). The 60 evaluation books are the same ones examined earlier. We had results for every prior policy before this numerical experiment. Transfer needs its own test.
