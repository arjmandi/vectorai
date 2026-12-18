# Does observing more of the relevance curve help the reader?

[Question](../TULIP.md) · [Prediction before grading](../TULIP-DECISION.md) · [Response model](../THEORY.md#943-a-profiled-response-to-a-proposed-quotation) · [Results at all scales](../results/tulip_scores.csv) · [Paired uncertainty](../results/tulip_paired.csv)

**Finer sampling revealed substantial changes of mind. It did not improve the selected evidence.** The chosen nested reader located 706, 1,074 and 1,253 complete quotations in 1,800 familiar book questions. It improved on the best earlier comparison at the two wider views. Direct readers given the same new signals went further. This is exploratory evidence about quotation location. There was no new answer evaluation or timing win.

## What moved between measurements?

For each of eight shortlisted locations, ask a [Qwen3 reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) whether the text **so far** answers the question. Use log odds as the reading. Stop at different word boundaries. Compare consecutive changes with a [differential equation](../TULIP-SIGNAL.md) whose input turns on at the beginning of a proposed passage, turns off at its end and may leave an effect after the end. Fit positive and negative responses while allowing an unrelated trend with length. Direct controls use the scores themselves, their changes, or just both endpoints. All have access to the earlier word predictors.

The [measured values](../results/tulip_signal_test.csv) include empty and full prefixes, sentence ends and successive eight-word cuts. Hold that grid fixed as the reference for the two coarser ones. Linear interpolation missed the following changes in the last-layer decision.

| Coarser measurements | Omitted scores | Wrong signs on those scores | Questions with any discrepancy | Hidden variation |
|---|---:|---:|---:|---:|
| Only endpoints | 240,713 | 51,233 | 1,776 / 1,800 | 43.26% |
| Also sentence ends and every 16 words | 85,548 | 4,124 | 1,532 / 1,800 | 13.57% |

Variation is the sum of absolute changes. Within a coarser cell, positive and negative motions cancel. Twice the smaller of those two amounts is lost, [exactly](../THEORY.md#940-what-a-finite-relevance-grid-does-and-does-not-determine). The finer grid may still miss changes between words. These are changes in a reader's judgment. They need not occur at the correct quotation.

## What changed on screen?

The [development choice](../results/tulip_choice.csv) used the 16-word grid with sentence ends and the fitted response. It was already seven phrases behind the strongest new direct choice at each of the first two levels on 480 development questions. Freeze it and the three direct choices before grading these 60 books.

| Reader or comparator | 48 | 112 | 224 |
|---|---:|---:|---:|
| Best earlier choice at each width, excluding unprotected diagnostics | 714 | 1,062 | 1,238 |
| **Chosen response equation** | **706** | **1,074** | **1,253** |
| Chosen direct endpoints | 705 | 1,071 | 1,243 |
| Chosen direct raw scores | 709 | 1,069 | 1,249 |
| Chosen direct changes | 707 | 1,073 | 1,254 |
| Best single direct policy by observed mean, raw scores and backward placement | 719 | 1,084 | 1,254 |
| Best direct by width, also attainable by nested choices | 727 | 1,085 | 1,257 |
| Response with every touched sentence kept whole | 679 | 1,072 | 1,259 |
| Response with the guard removed | 739 | 1,079 | 1,249 |

Against the union of 812 earlier alternatives and 155 new direct ones, the respective differences in percentage points were **−1.17 [−2.22, −0.50], −0.61 [−1.56, −0.17] and −0.22 [−0.89, +0.17]**. Their mean was −0.67 [−1.31, −0.41]. Each of 10,000 paired book draws reselected the best competitor. The same three point maxima survive restricting the recent comparison to 483 ordered choices. Including other response settings and whole sentences raises the last maximum to 1,259. Removing protection raises the first maximum to 739.

Compared with the development-selected direct endpoint reader, the equation changed average coverage by +0.26 [−0.24, +0.76] points. With the fit held fixed at eight words and the extra observations either supplied or withheld, the changes were +0.15 [−0.17, +0.44] for raw scores, −0.13 [−0.37, +0.11] for changes and −0.15 [−0.41, +0.09] for the response. More measurements did not reliably buy more complete quotations.

## What is the remaining obstacle?

The [placement certificate](../results/tulip_certificates.csv) closed the gap on the fitted objective for 1,797 of 1,800 questions. The largest remaining gap on any question was below 0.020 on its zero-to-one scale. The solver is already close to its own optimum. A better placement search alone offers little room **on that forecast**. Improving the evidence predictions or changing the available source locations can still change actual outcomes substantially.

The primary kept all earlier source positions and every touched sentence flagged by the original guard. Three first views were empty. A [wider vocabulary](../src/tulip_grade.py), including words like “although” and “until”, exposed omitted markers in 137, 166 and 189 views. These are warnings, not counted meaning reversals. Keeping whole sentences removed that class of warning, with 27 fewer complete quotations at the tightest allowance. Omitting the original guard cut 718 flagged sentences at the first width.

## Price

Across [24 fitting](../results/tulip_read_train.csv), [16 development](../results/tulip_read_val.csv) and [60 evaluation](../results/tulip_read_test.csv) books we recorded 448,683 observations. In evaluation, sharing causal histories reduced 44,089,879 logical prompt tokens to 6,733,417 projected positions. Expanded attention, intermediate layer logits, checks and all earlier retrieval still cost work. All 296 independently recomputed prompts across the 100 books matched on the measured logits. The evaluation run consumed about 4,516 seconds of recorded model elapsed time under concurrent activity, plus separate verification and other steps. The selected schedule would need 183,965 prefix observations against 28,800 for endpoints and 269,513 for the finer grid. This accounting measures proposals. It cannot establish a full-service speedup.
