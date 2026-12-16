# Can we see a weak quotation before we ask for help?

**A model that looked at nearby question words made smaller errors than our previous input on the 3,072 design questions. The difference between the exponential field and ordinary windows was inconclusive.** The field was inexpensive to evaluate. Its average advantage also failed to identify a safer group of questions to leave alone.

[Plan](../NEARBY.md) · [Two flows at a quotation](../THEORY.md#682-the-value-of-two-flows-at-a-proposed-quotation) · [Why the opening decision matters](LEVER.md) · [Rebuild](../REPRODUCE.md#hi-estimate-what-a-new-quotation-could-repair)

## What is the field?

Take a cheap proposed quotation and move toward it from each end of the paragraph. Whenever a question word appears, give it one unit of strength. Let that strength decay with distance until the word appears again. A word close to both sides of the quotation can support a different conclusion from one appearing only far away. Count words inside the quotation separately. All of these observations are available before buying another reading.

The field uses three scales of 4, 16 and 64 tokens. A window uses a hard cut at the same distances and the same number of inputs. Both methods weight less common question words more highly. A third control counts occurrences and records overlap and order without using the distances from the quotation. The window and the field both use ordinary source tokens retained in the index. The test did not require a separate neural encoding pass.

## Four forecasts

The location models predict which of eight candidates is the true paragraph, before paying and after buying just that candidate's reply. The other models address the 2,709 design questions where the free leader really is the correct source. One predicts how much the cheap quotation falls short of a perfect answer. One predicts the positive improvement of the full quotation at that address. The latter can be zero even when the first answer was wrong. These conditional forecasts are evaluated on a known group only in the analysis. The deployed predictor would have to estimate the chance of being in that group.

| Input | Source before | Free shortfall | Repair | Source after |
|---|---:|---:|---:|---:|
| Original features, 3,072 training questions | 0.017279 | 0.121585 | 0.108249 | 0.013392 |
| More free examples, 9,792 | 0.017289 | 0.118117 | 0.108249 | 0.013392 |
| Add lexical counts and order | 0.016739 | 0.117513 | 0.106724 | 0.013244 |
| Add fixed windows | 0.016691 | 0.116862 | 0.105635 | **0.013064** |
| Add exponential fields instead of windows | **0.016671** | **0.116172** | **0.105341** | 0.013200 |

Numbers are mean squared error, smaller is better. Location estimates use all 24,576 candidate records. The additional 6,720 fitting examples have no new paid observations. The third and fourth columns of estimates therefore share the same training rows at every input size. The complete [training record](../results/nearby_fit.csv) includes conditional counts, fit times and model hashes.

In the primary comparison the change in shortfall error relative to windows was −0.000691 [−0.001828, +0.000487]. Relative to the original smaller training set the change was −0.005413 [−0.007777, −0.003058]. The latter contrast includes **more training data and more features**. The pre-payment field chose the correct paragraph first on 88.41% of design questions. The corresponding small input achieved 88.18%. These are paired descriptive 95% intervals from 10,000 article resamples, with no adjustment for multiple outcomes.

## When does better calibration matter?

We looked at the 677 quotations with the smallest predicted shortfall among those whose initial paragraph was correct. With the field they accounted for 5.00% of the total available positive repair. Windows left 4.93% there. Ranking by the direct repair prediction left 6.10% there for the field versus 5.49% for windows. The field had the lowest average error on this prediction and a worse result in the very group where one would try to save a read. Both comparisons depend on knowing which paragraphs were correct for analysis.

On a single low-priority CPU thread, the median cost of preparing all exponential features for 3,072 questions was 14.70 ms. Windows took 14.43 ms. Building the predictor inputs and running the free models took a further 92.42 ms for the field. Its word features used 3,342,336 bytes, with another 30,302,208 for the expanded input tables. The 18 distinct trained models occupied 2,330,488 bytes and used 76.56 seconds of fit time in total. These measurements omit collection preparation, the initial locator and all paid neural work. A separate story experiment was running on the same machine.

[Accuracy](../results/nearby_accuracy.csv) · [Differences](../results/nearby_changes.csv) · [Paired article sums](../results/nearby_articles.csv) · [Preparation and forecast times](../results/nearby_timing.csv)
