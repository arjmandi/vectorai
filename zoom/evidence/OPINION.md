# Can we tell when to pay for a second reading?

**Selective review recovered much of the average benefit. It missed a meaningful share of the benefit where a document contains evidence.** The policy failed one of its two primary comparisons. This is a fixed menu of known statements. It gives each statement its own expanding view.

[Question](../SECOND-OPINION.md) · [Decision rules](../SECOND-OPINION-FIT.md) · [Model choices](../output/opinions/choices.json) · [Rebuild](../REPRODUCE.md#az-selecting-a-second-reader-before-looking-at-its-answer)

## The equation

One document gives 17 opportunities to ask a specialist. For each, the first reader estimates how likely the document is to mention the statement, which polarity it takes and which combinations of source spans would be required. A shared neural reader and a lexical model each supply a law on sets of spans. A second reading adds a statement-specific BERT.

For reader laws $P_0,P_1$ on possible markings, put $R=\log(P_1/P_0)$. The velocity of the probability of a marking $H$ is $P_t(H)[R(H)-E_t R]$. This is a gradient in the probability simplex with the Fisher metric. Its solution is the normalized geometric blend $P_0^{1-t}P_1^t$. A backward calculation handles dependencies in time linear in the number of spans. Normalizing the rows separately can change the answer. Development selected a lexical share of 0.30 in the first law and a specialist share of 0.40 in the second.

For each word limit the estimated value of perfect help is the chance of being silent or fitting all necessary sources, less the chance that the present answer already succeeds. Average that value over 48, 112 and 224 words. Buy complete second readings by a 0/1 budget calculation for each group of documents. No new scores are visible when purchasing. A [proof and counterexample](../THEORY.md#252-a-budgeted-decision-and-the-missing-lower-bound) show why this is an upper bound under the assumed law and why the actual specialist can waste all of that value.

## Fresh execution and a check against replay

Inspection rewards a correct silent decision. When a statement is mentioned, the verdict and every marked span must be present. Average the three inspection indicators, then average the resulting values equally across the 2,091 decisions in 123 test documents. The last column keeps only the 1,188 mentioned cases.

| Policy | Specialist windows | Warm seconds | All | Mentioned |
|---|---:|---:|---:|---:|
| First pass | 0 | 82.86 | 70.97% | 56.82% |
| Change of judgment | 1,604 | 517.20 | 71.15% | 58.47% |
| Possible improvement | 1,605 | 473.31 | **71.83%** | **59.09%** |
| Review everything | 13,004 | 3,123.98 | 72.04% | 60.63% |

At the one-eighth cap, the [buyer](../results/opinion_pairs_test.csv) chose 390 statements. It helped 59, hurt 34 and left the rest unchanged by this score. It was 6.60 times faster than full review. The first pass alone was 5.71 times faster than the buyer. Of the buyer's time, 398.51 seconds went to running the specialist. There was one [fresh run per policy](../results/opinion_live_test.csv). Load and batching can affect those totals. Do not infer a general speed advantage between buyers from a one-window difference. The [live and replay comparison](../results/opinion_parity_test.csv) found no difference in purchases, decisions or quotations.

## How strong is the result?

In [paired document resamples](../results/opinion_diff_test.csv) the all-case gain against the development-selected direct policy was +0.69 points [0.04, 1.41]. The gain over random review was +0.71 [−0.19, 1.70]. These two intervals use 97.5% coverage each. Both lower limits had to be positive. The random score averages effects over simulated purchase orders. There is no live timing for random review.

Against full review, the all-case difference was −0.21 points [−0.69, +0.30] but the mentioned-only difference was **−1.54** [−2.20, −0.87]. Against first pass alone the corresponding differences were +0.86 [−0.08, +1.87] and +2.27 [+0.97, +3.69]. Those intervals use 95% coverage. Full review is another imperfect answerer. The questions with missing support remain important even if many easy silences are right.

## What did numerical resolution change?

With [one forward step](../results/opinion_mesh_test.csv), two purchase decisions and two final verdicts differed from the analytic calculation. Four forward steps agreed on both counts while 427 individual display entries still differed. Even 64 forward steps left 17 entry differences. Eight midpoint steps agreed on all recorded entries. The score had already reached 71.83% at two forward steps. The analytic calculation took 0.67 seconds in this separate replay versus 0.86 with eight midpoint steps. These timings omit neural inference and include the diagnostic second blend over all columns. The analytic solution is an efficient reference. It cannot turn a specialist into a perfect witness.

The next [window-level rule](../MARKERS.md) asks whether buying only overlapping windows that complete the support of a span removes more cost. Its main evidence F1 metric differs from the inspection score here.
