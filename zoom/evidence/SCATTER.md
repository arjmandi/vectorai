# Buying beyond the first 64 passages

**The reader using 17.18% of the input tokens recovered 741 of the 742 complete evidence sets found by its exhaustive counterpart.** The one-step rule recovered the same 741. The earlier reader, which used a different interpretation of the replies, recovered 751 at the original 64-pair price. Better allocation gets very close to this particular reader's exhaustive result. The remaining limitation is what the reader recognizes and chooses to show.

[Plan](../SCATTER.md) · [Methods](../SCATTER-FIT.md) · [Equations §§449–451](../THEORY.md#449-a-word-budget-makes-the-value-of-a-display-an-expected-maximum) · [Costs](../results/scatter_test_bills.csv) · [Outcomes](../results/scatter_test_outcomes.csv) · [Paired uncertainty](../results/scatter_test_paired.csv)

## First, buy the right to make a fair comparison

The small second reader really scored all 512 nominees for each question. We preserved the existing 96 replies and acquired the 416 others. That took **1,124,032 additional pairs**, 311,584 on the eight development titles and 812,448 on the 20 test editions. The full test panel now has 999,936 scored pairs. Checks on 2,304 tokenizations agreed exactly. An additional 1,536 repeated pair evaluations across development and test showed zero difference from the earlier score.

The stored replies are hidden from the policy except for what it pays to reveal. We replaced unpurchased scores with invalid values in 280 audit runs over the first group of each test edition. All decisions, payment rounds and final scores were identical. The 3,816,345 hidden entries across those runs include repeated observations under different policies. [Development trace](../results/scatter_val_read.csv) · [Test trace](../results/scatter_test_read.csv) · [Audit](../results/scatter_audit.csv)

The first eight checks are mandatory. The new model predicts the possible replies at every remaining location, then estimates relevance for each of the 13 possible response ranges. Uninspected sites receive the mean under this forecast. A simpler control works directly with continuous scores, leaving uninspected sites at the first reader's estimate. Both [development selections](../results/scatter_interpret.csv) preferred a linear correction over a tree or an average of both, with a price coefficient of 0.75. These fits have different inputs and training examples from the [previous local model](INFLUENCE.md).

## What the actual purchases changed

Use the token cost of the first 64 pairs as a hard cap in each group of at most 32 questions in a book. Update prices all the remaining sites, spends half the available credit, recalculates the field and spends the rest. Local uses the derivative only at the starting point. Integral calculates prices over the whole path but spends once. Solo ignores competing readings. Broken rotates the price assignments within each question.

The requested view is 1,024 words with intact paragraphs. Completion means every marked source is present. Coverage credits individual sources. These two percentages give each of 19 eligible works equal weight. Counts pool all 1,861 gradeable requests. Mean checks and token charges include **all 1,953** test arrivals. These measures have different denominators.

| Purchase rule | Checks | Input tokens | Complete | Coverage | Count |
|---|---:|---:|---:|---:|---:|
| Eight only | 8 | 1,628 | 38.59% | 63.60% | 693 |
| First 64, also the selected static choice | 64 | 12,585 | 40.68% | 65.64% | 735 |
| First 64, continuous control | 64 | 12,585 | 40.74% | 65.69% | 734 |
| Shortest inputs first | 184.41 | 12,583 | 38.87% | 63.73% | 700 |
| Prior per token | 81.86 | 12,585 | 40.91% | 65.80% | 739 |
| Solo | 82.82 | 12,585 | 41.01% | 65.90% | 741 |
| Local | 87.43 | 12,585 | 41.01% | 65.86% | 741 |
| Integral | 87.49 | 12,585 | 41.01% | 65.86% | 741 |
| Broken | 86.37 | 12,585 | 38.66% | 63.80% | 695 |
| **Update** | **87.63** | **12,585** | **41.01%** | **65.88%** | **741** |
| Local in two stages | 87.65 | 12,585 | 41.01% | 65.88% | 741 |
| All 512, same bins | 512 | 73,263 | 41.06% | 65.92% | 742 |
| All 512, continuous control | 512 | 73,263 | 41.04% | 65.97% | 740 |

Update spent 24,578,152 of 143,083,115 tokens and checked 171,132 of 999,936 pairs, **17.18% of tokens and 17.11% of pairs**. It spent from 20 to 399 checks per question. On average, 37.33 of its checks lay outside the previous 64. Against the 64 prefix it gained eight complete answers and lost two. Local, Integral and Local in two stages succeeded on exactly the same questions as Update. The overlap with Solo was 739. Buying the shortest inputs maximizes opportunities to read many more paragraphs but performed poorly.

The best [mixture of prefix plans](../results/scatter_test_envelope.csv), allowed to use test grades at the same mean token price, scored 40.74% complete. Update's advantage over the development-selected prefix was +0.33 percentage points [−0.08, +0.72], with 20,000 paired book resamples and a common adjustment for 26 contrasts. Against Broken it was +2.36 [+0.28, +4.35]. Against the previous 64 reader it was −0.71 [−1.98, +0.55]. The stronger [contextual 96 reference](SWIFT.md) reached 43.17% completion and 67.96% coverage. Update trailed it by 2.15 points [−4.45, +0.25] and 2.08 [−3.62, −0.58]. The one-point quality requirement was missed even on the point estimates. Comparing traces gives no elapsed-time guarantee.

## How much precision did we need?

The [resolution test](../results/scatter_precision.csv) used the first 32 questions per edition, 640 in total. In each of two purchase rounds it compared the calculation at five Gaussian nodes to integration at 256 nodes. The second round used the actual answers bought in the first. The largest numerical price difference was $3.50\times 10^{-14}$ or less. All **51,377** optional purchases were the same. The direct computation took 4.99 seconds and the shorter one 0.51 under load, omitting the forecast and model. This establishes numerical agreement on this sample. Its effect on evidence was smaller than that of changing the reader.

## Which gain is still missing?

When every paragraph received a second opinion, the model predicted 2.24 relevant addresses per question, very close to the observed 2.23. On the 480 four-source requests, however, it predicted 2.67 where 3.40 were present. Without any word limit, all 512 candidates contained the required set on only 55.45% of these questions averaged over books. With the word limit, an answer-key selector could succeed on 250 individual requests. **Update and exhaustive inspection each solved the same 11.** In comparison, Update solved 425 of 459 single-source requests. Increasing search volume does not resolve the missing connections.

Keeping earlier selections locked, Update's complete evidence increased from 27.24% at 256 words to 33.02%, 39.69% and 43.50% at 512, 1,024 and 1,536. Starting afresh at 1,024 raised it to 41.01%. Preserving what a reader has already seen comes with a cost. None of these outcomes measures generated language or independent factual correctness.

[Counts and calibration](../results/scatter_test_forecasts.csv) · [Gained and lost cases](../results/scatter_test_changes.csv) · [Bin frequencies](../results/scatter_calibration.csv) · [Models](../results/scatter_models.csv) · [Source credits and data conditions](../INFLUENCE-SOURCES.md)

The numerical trees and ridge files in `output/scatter` use the same underlying sources as the earlier local model and the [training specification](../SCATTER-FIT.md). They contain aggregate fitted parameters, with no supplied right to the source texts or the other models. No formal privacy guarantee is made.
