# Can we afford a new question?

**16 December 2026.** [Service](../RAPID.md) · [Frozen choices](../RAPID-FIT.md) · [Earlier timing barrier](LAST.md) · [One-step inspections](../RIVER.md) · [Measurements](../results/rapid_test_quality.csv) · [Paired uncertainty](../results/rapid_test_paired.csv)

**One ready request fell from 9.86 to 3.09 milliseconds.** The smaller reader got five more complete answers than that 128-passage reference, with a different set of successes. The simpler static model at 2.76 ms was faster still. The new implementation clears the numerical cost target. The experiment leaves open whether the cheaper reader stays within one quality point on other books. The strongest trained original reader also finds forty more complete answers.

## What each comparison holds fixed

For each of 1,953 raw questions about twenty editions, return eight ordered paragraph addresses **and the actual text**. The first three must be a prefix of those eight. Give a hit for at least one source in the first three and completion for every required source in the eight. No generated answers are being timed. Average rates first within a work, grouping the two editions of the same novel, then over 19 works. Counts are ordinary unweighted numbers of requests. This distinction explains why a method with more successes can have a lower percentage.

All readers use one CPU thread with prepared books. Each method pays for the actual question, including term search, encoding, scoring, ranking and the answer bytes. Two randomized passes run in opposite order. We checked identical ordered results and work counts on both. [45 policies and 175,770 calls](../results/rapid_test_calls.csv) include the ten adaptive settings. Six [reference rankings](../results/rapid_test_parity.csv) matched previous service answers on every request. This is a new service comparison on familiar questions. No question from a test work entered the tree fits.

We fitted [13 scorers](../results/rapid_fits.csv) on 209,024 candidate records with 2,803 positives from 16 other editions. On the common 128 proposals, the same word match can be ordinary for one question and exceptional for another. Adding comparisons across the current list lets the small model recognize which is which. Only the scored group may contribute statistics. See [training](../experiments/rapid_training.py), [serving](../src/rapid_service.py) and [the measured loop](../experiments/rapid_clock.py).

| Reader | Hit at 3 | Complete at 8 | Complete count | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Original on whole book | 83.14% | 33.37% | 626 | 17.06 | 28.12 |
| Original on first 128 | 83.19% | 33.08% | 618 | 9.86 | 10.36 |
| Original with relative features | **85.27%** | **35.40%** | **663** | 11.73 | 12.85 |
| Fitted lexical control | 74.30% | 29.70% | 557 | 0.82 | 1.18 |
| Student trained on winners, mean only without correction | 79.99% | 32.47% | 604 | 1.30 | 1.72 |
| Same student with relative features | 82.78% | 33.19% | 623 | **3.09** | 4.27 |
| Student trained on vectors, relative | 83.17% | 33.36% | 627 | 3.09 | 4.29 |
| Static word vectors, relative | 82.48% | 32.97% | 620 | **2.76** | 3.95 |
| Selected adaptive student | 81.64% | 32.87% | 616 | 2.81 | 3.42 |

The p95 is over individual service calls. Means use the same equal work weights as the two quality percentages. The primary student needed 0.48 ms to encode a question, down from 8.93 ms for the original shortlist. Scoring rose from 0.69 to 2.08 ms. This identifies a practical way through the earlier [encoder bottleneck](LAST.md#what-happened-on-actual-requests). The important change is the entire smaller comparison and scoring procedure. The data cannot attribute that change to a differential equation.

## What survives the comparison?

* Against the original shortlist, the primary student returned the passages **3.19 times as fast** under the measured service contract. The adjusted interval for the speed ratio is 2.88–3.53. The hit difference is −0.41 points with interval −3.45 to +3.00. The completion difference is +0.11 points with interval −1.80 to +2.13. Completion [improved on 68 questions and fell on 63](../results/rapid_test_changes.csv). Against the full scan the time ratio is 5.52 with interval 4.37–7.05. Its two quality lower limits are −3.80 and −2.27 points. Both comparisons fail the one-point criterion on quality.
* The relative scorer beats the fitted lexical control by 8.48 and 3.48 points with adjusted lower limits 6.26 and 1.87. It costs 3.78 times as much. Against the local scorer its point differences are +1.53 and −0.12. Against static vectors they are +0.30 and +0.22, with a speed ratio of **0.89**. This comparison is the harder one economically.
* The [development choice](../results/rapid_choices.csv) uses the longest leading group affordable under 8,192 source positions, with at least eight passages. It paid for 81.66 passages and 8,115 positions on average. It saved about 9% of request time compared with the primary student and lost 1.14 hit points. Given the same mean time, [mixtures of direct policies](../results/rapid_test_mixtures.csv) chosen with hindsight scored 82.76% hit and 33.23% completion. These two maxima permit different lotteries. The adaptive rule trailed both. A different 95% mass setting looks appealing at 83.12%, 33.74% and 4.45 ms. That setting was **not** the development choice.
* In the 509 four-source cases the primary student hit a source in 420, yet completed **three**. The adaptive reader completed four. Even the trained original with the same 128 proposals completed three. A faster match to the first clue has little effect on this problem.

All adjusted intervals above use 20,000 paired resamples of the 19 works with a simultaneous Bonferroni adjustment for the specified 30 contrasts. The earlier editions and questions have informed design decisions elsewhere. Sampling intervals cannot correct for that reuse.

## What does ownership cost?

[Inventory](../results/rapid_test_inventory.csv) covers the new book arrays, the original 26.54 MB of text and the shared model files. The primary student uses 14.23 MB of shared parameters and tokenizer, down from 134.32 MB for the original shortlist without a fitted correction. Total stored sizes including these files are **1.127 GB and 1.232 GB**, respectively. The student still needs 1.086 GB for the written books before loading and expanding the arrays. The static variant needs almost as much stored data. Counting the shared model alone would exaggerate the gain.

The primary student's measured preparation across twenty editions took 32.24 seconds to write and 0.38 to open the records. The original shortlist uses earlier measured writing costs and current loading. These totals combine separate stages. The [10,000-requests-per-edition projection](../results/rapid_test_volume.csv) gives 658 seconds for the primary student, 3,429 for the original shortlist, and 572 for the static competitor. It extrapolates from the observed queries, without rerunning 200,000 unseen requests or charging either side for training. Fitting the 13 scoring models alone took another 175 seconds apart from teacher training, example construction and model selection.

**Decision.** Keep the compact question encoder and the cheap static competitor in subsequent trials. The opportunity is to recognize different evidence roles and reserve expensive work for cases where a new match could change the returned text. Matching a slow reference at point estimates does not establish a twofold advantage over the cheapest credible alternative.
