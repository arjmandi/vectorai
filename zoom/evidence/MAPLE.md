# Can we predict the context field before running the full reader?

[Design](../MAPLE.md) · [Teacher measurement](ROWAN.md) · [Small model](../src/maple.py) · [Reproduction](../REPRODUCE.md#jx-predict-context-influence-before-a-joint-read)

**Yes, with a measurable loss.** Keeping half the paragraph selected by a mixture of predicted endpoints and context influence reproduced the original reader's word interval in **1,544 of 2,048** cases. Matched attention reproduced 1,482. The 62 extra agreements are 3.03 points [1.44, 4.76] in 10,000 paired article resamples. Both used the same predictor and retained exactly the same number of wordpieces. This was the prespecified comparison. Using the full model to identify the influential words first reproduced 1,633 intervals and a window built around the known answer reproduced 1,714. Neither of the latter two can avoid the initial read.

## What was available before the read?

Just the question representation, the stored per-word index, the token identifiers and positions. The [training code](../experiments/maple_fit.py) used 74,546 question–paragraph pairs, with an equal number of source and rival paragraphs. A single 190,152-parameter model estimated five distributions per passage. The outputs were committed to a [local file with a public fingerprint](../results/maple_offers.csv) before measuring the full model on this group. One complete forecast of 320,927 positions took 0.279 seconds using the prepared inputs. This excludes retrieval, making the inputs and reading the selected words.

The 1,024 questions from 48 articles each supplied an annotated paragraph and a highly ranked alternative. This is a controlled comparison on a different group of SQuAD training articles from those used to fit and select this predictor. Pretrained readers may have seen the articles. A new-question service would have to find the paragraph on its own.

| How we chose the words | 25% kept | 50% kept | 75% kept |
|---|---:|---:|---:|
| Predicted endpoints | 1,044 | 1,389 | 1,672 |
| Predicted attention | 1,043 | 1,376 | 1,668 |
| Predicted influence | 1,258 | **1,557** | 1,808 |
| Endpoints with attention | 1,131 | 1,482 | 1,718 |
| Endpoints with influence | 1,254 | **1,544** | 1,794 |
| Full reader first, then its mixture with influence | 1,359 | 1,633 | 1,870 |
| Full reader first, then its answer window | 1,628 | 1,714 | 1,801 |
| Random positions | 132 | 382 | 885 |

Entries count exact agreement with the original endpoints for the same pair. The mixtures use 55% endpoint weight. At half length the primary method gained 7.57 points [6.11, 9.12] over using predicted endpoints alone and lost 0.63 points [−1.81, 0.54] to predicted influence alone. These intervals are descriptive. Neither perceptual similarity nor correct human answers were scored. [Complete counts](../results/maple_agreement.csv) · [Paired comparisons](../results/maple_differences.csv)

## Why did it help?

At half length the attention mixture removed an original endpoint in 23 cases. In another 543 it retained both endpoints but the reader changed its answer. The influence mixture removed an endpoint in 30 cases and changed an answer despite keeping both endpoints in **474**. Saving 69 context-dependent answers more than offset the seven extra endpoint failures. These are differences of counts between methods, without assuming the same individual questions switched both ways.

On the annotated paragraphs, the gain was 943 versus 905 agreements, or 3.71 points [2.21, 5.18]. On highly ranked alternatives the gain was 601 versus 577, or 2.34 points [−0.60, 5.37]. Most of the remaining disagreements were on alternatives. The full reader can give an unstable answer when a passage contains no answer at all.

Attention itself was **easier to predict**. Average total variation was 0.079 for attention, 0.270 for influence and 0.331 for late influence. Yet picking the top half by predicted influence retained 77.46% of actual influence, versus 84.19% if known exactly and 50.20% in expectation at random. The same figures for attention were 59.32%, 62.18% and 50.20%. A diffuse distribution can be predictable and still provide little guidance on which words to keep. [Field measures](../results/maple_accuracy.csv)

## Limits and computational record

Six [training passes](../results/maple_fit.csv) took 175.78 seconds including setup and validation. The last checkpoint minimized the weighted validation divergence, 2.367 versus 2.749 at the first pass. It occupies 762,413 bytes locally. This cost excludes generating the teacher's training labels. An initial run was interrupted before the first checkpoint when memory pressure rose. A [192 MiB cap on idle MLX buffers](../experiments/maple_cache.py) allowed the same training to finish. All eight reported training losses at updates 0 through 700 agreed to the six displayed decimals. The timing begins with the successful run.

The effect is an intervention on the selection score in one shared network. It does not show that training on derivative targets is essential or that a differential equation is the only way to approximate them. At 50% the reader still changed 504 answers. A fair runtime test has to count the question tokens as well as the passage, forecast the positions actually needed, and compete against readers allowed to use the same index and preparation schedule.
