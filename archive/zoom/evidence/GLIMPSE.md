# Can we identify a chapter before the reader finishes describing it?

**Where a word occurs helped greatly when we had only 24 words of the request.** With the new position and order reader, the intended chapter won 68.05% of the time by equal book weight. Our earlier full-vocabulary reader reached 53.35% at the same limit. With whole requests the new reader recovered 861 of 949 addresses versus 833. Isolating the value of order was less conclusive. Adaptive reading used 52.57% of the words, just over the 50% target.

[Study](../GLIMPSE.md) · [Writer](../GLIMPSE-WRITE.md) · [Learning and decision](../GLIMPSE-FIT.md) · [Clock](../GLIMPSE-LIVE.md) · [Rebuild](../REPRODUCE.md#in-read-first-mentions-in-order)

## What is the field here?

Imagine a description names a garden, a letter and a train. For each of these words the writer stores a pair of numbers indicating where in the chapter we tend to see it. Map the first position to the start of a semicircle and the last to its end. Average the coordinates for repeated occurrences. Weight the result by how distinctive the word is. Repeat at four angular frequencies. These are properties of the chapter and are computed once.

As the description comes in, the first mention of each recognized word supplies one movement $v$. Let $X$ be the running two-dimensional position and $A$ twice the signed area traced. During one unit of time,
$$
 X'=v,\qquad A'=X_1v_2-X_2v_1.
$$
The [closed solution](../THEORY.md#770-reading-the-order-of-hints-through-a-differential-equation) adds the interaction of this clue with all previous clues in one step. If the letter came before the garden, this can change the answer even when every individual frequency and every measure of how close the word locations are stays the same. We also [derived the gradient](../THEORY.md#772-joining-two-streams-and-the-derivative-of-an-interaction) giving the effect of deleting each clue. No model generates a drawing. A learned model reads the result of this differential equation and the other source statistics.

## What accounts for the difference?

The earlier [BookSum](https://aclanthology.org/2022.findings-emnlp.488/) partition supplies 128 fitting, 19 validation and 15 test books with at least two aligned chapters. Fitting used 7,623 descriptions. We selected the penalties, strongest full reader and stopping thresholds on 1,312 more. The test panel was familiar from [earlier work](BOOKS.md). A supplied book title narrows this problem substantially. These descriptions were written as summaries, and clues at the start of a summary may tend to describe the start of the chapter. Ordinary questions may behave differently.

| Available request words | Prior word index | Fitted counts | Plus positions | Plus order | Correct with order, pooled |
|---|---:|---:|---:|---:|---:|
| 24 | 53.35% | 55.55% | 67.57% | **68.05%** | 585 / 949 |
| 48 | 65.56% | 69.76% | **77.87%** | 77.41% | 694 / 949 |
| 96 | 80.12% | 82.43% | 87.77% | **88.99%** | 809 / 949 |
| 192 | 91.46% | 90.74% | 91.03% | **92.56%** | 845 / 949 |
| All | 92.86% | 92.25% | 93.00% | **94.18%** | 861 / 949 |

Each percentage gives chapters equal weight within a book and books equal weight after averaging descriptions per chapter. The count column uses single first-index decisions and gives every request the same weight. In the 24-word condition, the position-only reader had more individual hits at 590 yet slightly lower book-weighted accuracy. At full length, cosine TF-IDF scored 89.55% and BM25 79.81%. The original [attention equation](CONE.md) at the assigned settings achieved 45.18% on these same books. The new calculation changes the score itself.

Primary comparisons used the mean of the shortest and full conditions. The order model gained 8.01 percentage points [5.60, 10.30] over the earlier index and 7.22 [4.43, 9.79] over fitted counts. Against positions alone the gain was **0.83 points**, with a lower limit of **−0.00041 points** and upper limit +1.74. The lower limit is just below zero. The test required a positive lower bound for all three comparisons. It failed. Do not round this into a positive result. The separate comparison against the earlier reader was +14.70 [10.39, 19.02] at 24 words and +1.32 [−0.87, 3.33] at full length.

Reversing the sequence of first mentions without changing any counts or position statistics reduced full accuracy from 94.18% to 59.98%. This establishes reliance on order. The position-only fit shows how well a reader could have done without relying on it. The two comparisons ask different questions. Of the 60 penalized optimizations, 46 converged under the numerical rule. Fourteen reached the 320-iteration limit. The largest remaining absolute gradient component was below 0.000039. All predictions used the scheduled final coefficients.

[Every fixed setting](../results/glimpse_test_fixed.csv) · [Paired title intervals](../results/glimpse_test_contrasts.csv) · [Validation](../results/glimpse_val_fixed.csv) · [Fits](../results/glimpse_fit.csv) · [Choices](../output/glimpse-choice.json)

## The reader that asked for more

When the request was still coming in, the chosen rule allowed a stop at 96 or 192 words if the gap in chapter scores reached three. Otherwise the reader asked for the rest. A terminal signal required a decision at the current stage. The best validation accuracy with this schedule missed the preferred validation tolerance even with the best threshold. The fallback picked the most accurate rule.

- In test it stopped early on 559 requests. It used 127,783 of 243,064 words and 4,249,452 of 7,439,793 postings. It recovered 846 addresses, or 93.54% by book weight. The best randomized mixture of fixed limits in hindsight reached 91.22% at that same word cost. It selected 96 or 192 words independently of the request.
- Compared to the strongest full reader, which was also its own full model, the change was **−0.65 points [−2.14, +1.27]**. The allowed losses were 0.5 points in the mean and one point at the lower confidence limit. Both failed. The earlier word index running adaptively reached 92.81% at 78.19% of the words.
- There were 25 losses and ten gains relative to full reading. **Twenty-one losses and eight gains happened after the entire request had already arrived.** Those changes came from applying the current prefix model instead of the full model. They saved no words. Four losses and two gains came from real early exits. The validation data showed the same decision error. This gives a specific way to improve the policy without opening any additional words.

[Adaptive outcomes](../results/glimpse_test_adaptive.csv) · [Stopping conditions](../results/glimpse_test_conditions.csv) · [Price comparison](../results/glimpse_test_prices.csv) · [Where the loss occurred](../results/glimpse_live_ends.csv)

## Was the new calculation cheaper?

| Work on all 949 requests | Time | What was already available? |
|---|---:|---|
| Enumerate 135,858,836 term pairs | 354.29 ms | Stemmed requests and posting lists |
| Solve the order equation | **44.89 ms** | Same inputs |
| Prior word index, full service | **82.47 ms** | Open book and warm tokenizer |
| Order reader, full service | 124.68 ms | Same |
| Order reader, adaptive service | **86.66 ms** | Same |

The equation ran **7.89× faster** than explicit pair enumeration. All answers agreed and the largest score difference was below $6.47\times10^{-14}$. Both calculations use the same features. The more relevant service advantage against reading to the end was **1.44×**, below 2× and still slower than the previous full word index. Across 24 service configurations, the implementation agreed on every deterministic answer, level, word count and posting charge. Seven shuffled rounds after warmup used one CPU thread on a shared machine. These figures exclude network access and display. The simple contribution of word counts can be computed without either equation or pairs.

The combined 15-book research index took 29,466,784 bytes on disk, including 13,041,720 bytes for location moments and 2,608,344 for the prior. It cost 1.76 seconds to prepare, plus 0.036 seconds to save. The resident numeric buffers of the order reader use another 28,931,348 bytes across all titles when loaded alongside the archive. One set of order weights occupies 4,640 bytes. The earlier direct reader's serving buffers total 4,152,080 bytes. Both need a vocabulary, shared stemming code and working memory. The shared prior uses its [original trained estimator](../ADDRESS_SELECTION.sha256) at writing time. These sizes leave out the edition needed to display the original words. The 49.79 seconds to encode requests for the earlier BGE attention comparison are a separate measurement and do not enter any speed ratio.

[Measured service](../results/glimpse_live_clock.csv) · [Numeric check](../results/glimpse_live_numeric.csv) · [Raw rounds](../results/glimpse_live_times.csv) · [Book ledger](../results/glimpse_books.csv) · [Native code](../native/glimpse.cpp)
