# Did a cheaper first answer pay for itself?

**The earlier 320-unit rule is still the best choice on these recordings.** The new seven-layer opening saved 19.48 seconds across 30,000 questions. It lost 3.68 F1 points on the 480 questions where the correct passage was difficult to locate. The goal allowed a one-point loss and required a saving of at least 132.56 seconds. Neither test passed.

[Plan](../COURIER.md) · [Initial selection](RECHECK.md) · [All measured times](../results/courier_times.csv) · [Grades](../results/courier_scores.csv) · [Uncertainty](../results/courier_effects.csv) · [Decision](../results/courier_decision.csv) · [Reproduce](../REPRODUCE.md#fe-measure-the-complete-cost-on-30000-questions)

## A first answer competes with buying more evidence

A search returns eight passages. A cheap locator nominates one passage and a likely quotation. A short reader looks at up to 48 passage positions and the question. The controller can accept the reply, check further passages in full or return to the first one. The primary method chose purchases using the short reply and its scores, then compared the answers directly. The previous 320-unit competitor can spend its allowance without buying that short reply.

We fixed the [fourteen services](../results/courier_menu.csv) before measuring any new comparison. The [earlier grid](../results/recheck_selection.csv) selected the plain seven-layer reader. It had come closest to the four targets on the 3,072 design questions. The transported reader estimating information outside the visible window entered as a separate competitor. One unit of the allowance is one token through twelve layers, before padding. The allowance is averaged within each block of at most 128 requests.

## The measured tradeoff

| Reader and allowance | Answer F1 | Right passage | Late F1 | Hard F1 | Seconds |
|---|---:|---:|---:|---:|---:|
| Eight full reads | 85.48 | 91.18 | 65.45 | 55.45 | 814.55 |
| **Earlier greedy, 320** | **85.24** | **90.85** | **67.01** | **55.35** | **265.11** |
| Earlier integrated allocation, 256 | 84.76 | 90.77 | 68.94 | 52.23 | 211.79 |
| **Selected seven layers, 320** | **84.41** | **90.32** | **63.99** | **51.78** | **245.63** |
| Low budget, 128 | 76.38 | 86.30 | 67.73 | 50.01 | 140.04 |
| Wait for a rival, 256 | 83.16 | 90.24 | 68.24 | 56.22 | 228.61 |
| Transport outside context, 256 | 82.78 | 89.34 | 69.56 | 56.88 | 211.46 |
| Matched averages, 256 | 82.77 | 89.33 | 69.83 | 56.93 | 210.89 |
| Matched plain, 256 | 82.52 | 89.30 | 69.11 | 57.57 | 210.69 |

Answer F1 measures overlap with a human reference on a 0 to 100 scale. The source column is a percentage. Late restricts the score to the 1,244 cases where retrieval placed the correct passage fourth to eighth. Hard uses the 480 cases where the locator placed it fourth to eighth. The groups can overlap. Their membership played no part in live decisions. No returned source was displaced from its recorded rank in the common list.

Only the first two services in this table cleared the four one-point thresholds in the pooled data. The earlier greedy reader passed on the pooled means even though it failed the hard-case limit in the first two collections. Its changes there were −1.50, −1.27 and +3.06 points. The cheaper 256-unit integrated method would enter the comparison if we dropped the two subgroup conditions. A change to the quality definition also changes the speed target.

The transported reader did well on late and hard cases at a cost to the overall mean. Replacing it with simple averages on the same budget changed the four results by less than 0.3 points apiece. These two configurations include their own controllers. The comparison gives little evidence of a unique advantage for this field.

## How strong is the result?

The selected reader finished **3.316×** as fast as eight full reads. Against the fastest qualifying competitor it achieved **1.079×** [1.076, 1.082]. A one-sided lower bound adjusted across the planned comparisons was 1.075×. The required time was at most **132.56 seconds**. Even the cheapest low-budget service took 140.04 seconds and failed the accuracy test.

| Selected reader minus eight full reads | Change in points | Marginal 95% interval | Adjusted lower limit |
|---|---:|---:|---:|
| Answer F1 | −1.07 | [−1.33, −0.81] | −1.45 |
| Correct passage | −0.86 | [−1.14, −0.58] | −1.26 |
| Late F1 | −1.46 | [−3.15, +0.20] | −3.88 |
| Hard F1 | −3.68 | [−5.93, −1.39] | −6.84 |

There were 154 articles in three disjoint collections of 10,000 questions. We resampled articles for quality and blocks for time, always within the same collection, for 20,000 draws each. We fixed index fees in the time resampling. The simultaneous lower limits divide 5% by 17 comparisons. None reached −1 on quality. The hardest group has far fewer observations than the overall mean. Even so, a large observed loss recurred in each collection.

The [article sums](../results/courier_articles.csv) and block timers reproduce every decision without the source material. The questions came from the SQuAD training release and were used in earlier experiments on this project. The base reader may have encountered them during training. This measures a known workload on one machine. We did not repeat training or hardware runs for uncertainty.

## What did we pay for?

| Seconds over all three collections | Earlier greedy | Selected seven layers | Transport |
|---|---:|---:|---:|
| Build and reopen index | 20.58 | 20.58 | 20.58 |
| Retrieve eight passages | 20.83 | 20.83 | 20.82 |
| Locate quotations | 14.76 | 14.86 | 14.84 |
| Short opening | 0.00 | 21.73 | 35.38 |
| Main reader | 207.52 | 166.06 | 118.29 |
| Predict and decide | 0.82 | 0.78 | 0.83 |
| Packing, waiting and returning text | 0.60 | 0.81 | 0.72 |
| **Total before rounding** | **265.11** | **245.63** | **211.46** |

The opening saved 41.46 seconds in the main reader compared with the earlier rule. The short answer itself cost 21.73. Even eliminating the entire prediction and decision step would save less than one second in this comparison. The selected reader returned the same source and span as eight checks on 95.76% of requests, versus 97.10% for the earlier rule. The bottleneck is deciding which expensive answers can safely be skipped.

The totals start with a loaded service. Shared startup took 0.48–0.50 seconds per collection. A separate warm-up used sixteen requests. The [student fits](OUTSIDE.md) took 1,171–1,186 seconds each. The selected reader adds 43,018,930 bytes of trained weights and 113,296 bytes of controller parameters. Its three indexes occupy 37.45–38.72 MB each, compared with about 5.66–5.85 MB for the direct reader. Training, grading, startup and warm-up are outside the measured times. Each service pays for its full index, tokenization, padding, repeated reads and output.

[Could an ideal router or a faster common kernel close the gap?](UNION.md)
