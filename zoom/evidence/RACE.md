# Can we learn to bring the last piece of evidence forward?

The core idea is to value a paragraph partly by **what the reader is still waiting for**. Fitting this objective on entire 512-candidate lists gave a modest improvement over the existing index. The stronger direct correction was close. Recovering four pieces of evidence remains the dominant failure.

[Problem](../RACE.md) · [Calibration plan](../RACE-CALIBRATION.md) · [How to differentiate the field](RACE-FIELD.md) · [Derivations, §§127 to 131](../THEORY.md) · [Reproduction, U](../REPRODUCE.md)

## 1. Train a small model once

Each paragraph has a clock. Its rate comes from the current question and the address features. Under the training model, a reader has exponentially distributed patience in words. The objective rewards reaching all marked passages before that patience expires. The distribution is a design choice. At test time a fixed word budget, a priority order, skipping and locking take its place. The gap between those two rules is one reason to test directly on displays.

For the first experiment we froze the [fragment index](FRAGMENTS.md) and fitted a correction over all 512 positions. We used 1,379 intact lists on 16 fitting books, 706,048 positions and 3,255 required locations. Each vector combines 287 existing features with 12 score and length statistics. The correction sees no reference or book identity. The eight loss and architecture variants share a training schedule of 12 epochs. Development on eight other books chose checkpoints, the strength of the correction, the price of words and the final policies by complete plus half partial credit. Missing passages stay in the test denominator. The test titles have been used in earlier experiments.

One integral model took about 17 seconds to fit on cached data. With the epoch-seven model the recorded feature preparation and prediction stages for 1,953 requests took about 0.65 and 0.36 seconds. These stages start from saved per-address inputs. Reading, indexing, candidate retrieval, feature production, batching and display construction have separate costs.

[Training](../results/race_fit_correct_integral.csv) · [Question costs](../results/race_forecast_test.csv) · [Frozen choices](../output/race-corrections.json)

## 2. What the loss changes

Scores are percentages of complete and fractional recovery, averaged equally over 19 primary titles, 1,861 questions. The single display has 1,024 words. The locked path averages four views capped at 256, 512, 1,024 and 1,536 words. Early selections must stay on the path.

| Correction or control | Single, % | Locked path, % |
|---|---:|---:|
| Original unreviewed ranking | 41.01 / 65.29 | 35.64 / 58.22 |
| Chosen direct correction | 41.15 / 66.17 | 35.88 / 58.86 |
| Positives before every distractor | 41.21 / 65.60 | 35.95 / 58.77 |
| Substitute the mean blocking rate | 40.94 / 65.52 | 35.96 / 58.77 |
| Integral with actual costs | **41.71 / 66.19** | **36.19 / 58.94** |
| Development winner across all objectives | 41.12 / 65.74 | 36.19 / 58.94 |
| Earlier 400M model with 32 paid reviews | 42.83 / 67.56 | 37.76 / 61.15 |

The development winner for the single display used equal costs. Its +0.11 point difference from the original in complete recovery has an interval of [−0.73, +0.95]. The narrower, predeclared survival family picked the actual-cost integral for both contracts. On the single display that model gains 0.70 [+0.005, +1.38] points over the original, 0.77 [+0.10, +1.41] over the mean approximation and 0.56 [−0.03, +1.24] over the direct correction. The first interval barely clears zero. None of these intervals corrects for multiple comparisons.

On the locked path, the development choice gains 0.56 [+0.09, +1.05] points of complete and 0.72 [+0.41, +1.04] points of fractional recovery over the original. The difference in complete recovery against the direct correction is +0.32 [−0.004, +0.61]. With four required passages, average complete recovery rises from 2.13% to just 2.67%. We investigated where the missing evidence went in the [budget study](ALLOTMENT.md).

[Scores](../results/race_correction_test.csv) · [Paired intervals](../results/race_correction_test_diff.csv) · [Title breakdown](../results/race_correction_test_books.csv)

## 3. Teach the reader what has to be found together

The 512 proposals and display rule stay fixed. For each question select the earlier 32 proposals and 64 additional high-priority alternatives, ordered by the cheap reader. A second 32M model now reads the actual question and individual paragraph. The adaptation fits layers 3 through 9 and the scoring head of the [released Ettin reader](https://huggingface.co/blog/ettin-reranker). It sees 1,633 aligned questions in 16 earlier books, with missing positives deliberately represented during training and difficult negatives drawn from the 512 candidates. Each pass covers 15,560 pairs and about 3.25 million input tokens. Neither positive insertion nor gold evidence is available at deployment.

Two fits use the same examples. The direct fit learns a relevance label. The other fit gives higher value to finding all of a question's supporting passages before the reader's patience runs out. Calibrate review and prior jointly on separate books and choose using both the single and progressive displays. The survival fit at the second epoch was selected. The comparison is exploratory on the previously used test books.

| Reader, 1,024-word single view | Complete | Coverage |
|---|---:|---:|
| Unreviewed selected prior | 41.71% | 66.19% |
| Released 32M, 96 passages | 41.40% | 66.62% |
| Direct fit, 96 passages | 42.89% | 67.35% |
| Survival fit, 96 passages | **43.34%** | **67.84%** |

The selected model gained 1.94 points over the released one [1.19, 2.67], 1.63 over its unreviewed prior [0.64, 2.45], and 0.45 over direct fitting [−0.26, 1.11]. Against the earlier 400M model operating on 32 proposals the completion difference was +0.51 [−0.58, 1.60]. The gain over the released 32M reader supports task adaptation. Uncertainty still includes no gain for the specific loss. A wider menu and a different calibration can also matter in the 400M comparison.

[Design](../RACE-REVIEW.md) · [Reader outcomes](../results/race_reader_test.csv) · [Paired uncertainty](../results/race_reader_test_diff.csv)

## 4. Buy reviews at their actual token prices

Within each arrival block of at most 32 questions, price nine widths from zero through 96 at the actual number of input tokens, up to 384 per pair. Estimate what a new ranking would buy using a stronger reader's distribution over whole explanations. Maximize the sum of these predicted changes under one budget. A second variant can see a paid first response before committing to the rest. The proof in [§§142 to 144](../THEORY.md#142-when-a-stronger-reader-can-teach-a-cheaper-purchase) separates exact budget optimization, uncertainty about future outcomes, and the mechanics of assembling input IDs.

At a quarter of full tokens the selected one-wave policy spent about 4,680 tokens per question and completed 42.53%. Two waves completed 42.54%. The retrospective fixed mixture at matching token cost reached 42.68%, putting the first difference at −0.15 points [−0.71, +0.19]. The hindsight chooser could reach 46.15% using only 1,225 tokens. This is a material gap in predicting *which* revisions help. It cannot be closed just by accelerating the same optimizer.

[Budget protocol](../RACE-PURCHASE.md) · [Matched opportunity cost](../results/race_budget_frontier.csv) · [Block charges](../results/race_budget_test_blocks.csv)

## 5. Recompute just the calls selected in deployment

**Question.** How much of the saving comes from the smaller network, and how much from varying the depth? Here every system receives the same measured CPU shortlist pass over 20 books. It costs 157.56 s per workload after 2,679.29 s of one-time source preparation. The deployment then opens a token table where applicable, issues the required model calls, assembles both the single and progressive outputs, and recovers text. The 1,953 requests were measured in 68 arrival blocks. Accuracy in this table uses 1,861 aligned cases over 19 titles. Warm times are staged totals, including planning and output. All active methods also pay for their token table in first-use totals. Shared checkpoint startup is separate.

| Reader | Mean calls | Warm s | First use s | Complete | Coverage |
|---|---:|---:|---:|---:|---:|
| No review, original | 0 | 161.90 | 2,841.19 | 40.89% | 65.24% |
| Released 32M, old proposals | 32 | 289.38 | 2,979.60 | 40.60% | 65.67% |
| 400M, old proposals | 32 | 2,526.52 | 5,216.73 | 42.83% | 67.66% |
| Selected prior | 0 | 163.51 | 2,842.80 | 41.55% | 66.35% |
| Adapted 32M, eight fixed | 8 | **201.58** | 2,891.80 | 42.18% | 67.02% |
| Adapted 32M, 24 fixed | 24 | 269.08 | 2,959.29 | 42.57% | 67.47% |
| Adapted 32M, 48 fixed | 48 | 367.15 | 3,057.37 | 42.69% | 67.54% |
| Adapted 32M, 96 fixed | 96 | 554.40 | 3,244.61 | **43.17%** | **67.96%** |
| Adaptive, one quarter | 23.52 | 265.61 | 2,955.82 | 42.36% | 67.32% |
| Adaptive, one half | 47.32 | 363.00 | 3,053.21 | 43.01% | 67.68% |

At 96 fixed, the warm price fell by a factor of **4.56** [4.30, 4.79] against the 400M control, even while reading three times as many paragraphs. Completion differed by +0.34 points [−0.62, 1.33] and coverage by +0.30 [−0.39, 1.11]. The first-use ratio was 1.61 [1.46, 1.81]. The eight-fixed version was **12.53×** [10.76, 14.39] faster warm, or **1.80×** [1.59, 2.11] including preparation, with point losses of 0.65 and 0.64. Those losses' intervals extend beyond one point. The progressive version at 96 fixed averaged 37.54% complete and 60.79% coverage against 37.75% and 61.13% at 400M. The reading contract matters.

**Incremental value of adaptation.** At half cost, completion gained 0.25 points [−0.31, 0.61] over a retrospective mixture of 24 and 96 fixed at the same warm seconds. At quarter cost it lost 0.19 [−0.76, 0.19] to a matching mixture of eight and 24. A simpler adaptive method at 264.88 s reached 42.54%. The selected quarter method took 9.51 times less warm time than the large model. This does not establish a speed advantage over the best matched direct method.

**Implementation check.** One shared tokenizer permits assembling a pair from its separately stored parts. Across the 187,488 test pairs (36,595,817 token positions), the token preparation audit counted 25,264,512 bytes of reusable IDs. Direct tokenization took 63.48 s. Constructing the table took 10.55 s, quoting lengths 0.11 s and fetching the test pairs 0.34 s. The actual live deployment measured a fresh 10.92 s for construction. The accelerated network uses a different arithmetic precision. All live quality entries are regraded from its outputs. Neither a high rank correlation nor a close aggregate score is proof of identical responses.

[Deployment protocol](../RACE-SERVICE.md) · [GPU checks](../results/race_device_gpu.csv) · [Tokenization](../results/race_tokens.csv) · [Service results](../results/race_live_test.csv) · [Paired intervals](../results/race_live_test_diff.csv) · [Optimistic price controls](../results/race_live_test_frontier.csv)
