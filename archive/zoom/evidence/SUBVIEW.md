# Can an AI learn the value of the inside of a summary?

**Yes for one specific measurement.** On 13.74 million intermediate intervals in the long scientific summaries, the predicted contribution error fell by 35% after teaching the model about the source's internal structure. When choosing the actual short, medium and long summaries, the new reader scored 29.80 and the strongest matched control 29.81. The new scientific question is which errors matter enough to change a good reading decision.

[Design](../SUBVIEW.md) · [Training and choices](../SUBVIEW-FIT.md) · [Check](../SUBVIEW-CHECK.md) · [Mathematics, §§263–265](../THEORY.md#263-a-field-for-phrases-with-an-exact-reduction-between-resolutions) · [How to expand one fixed offer](ROUTE.md)

## 1. Data and question

A short view, a contribution summary and an abstract can reward three different parts of a paper. Given an article and proposed extracts, can we infer how close each intervening sublist comes to a **hidden** reference? A reader of the book sees its text and the prediction. The exact reference is available to teach this calculation on training examples and separately to check it on held-out examples.

The [source audit](../results/subview_sources.csv) started from 44,946 rows in the eight previously frozen [SciZoom](https://arxiv.org/abs/2603.16131) shards. We excluded all earlier groups by title and identifier, checked the copied abstract filter and retained 25, 449, 189, 0, 0, 0, 0 and 256 articles by shard. The [919 article IDs](../results/subview_inventory.csv) are disjoint from the 19,935 earlier papers. This is a new held panel within an extensively used collection. There are 730 ICLR, 133 NeurIPS and 56 EMNLP papers. They span 2021 through 2023, so this is not a forecast into a future publication year.

The [original working panel](../results/subview_summary_older.csv) had 1,044 main and 176 additional papers. It informed subsequent questions. Results on both old groups are kept separately. We fit new models on 1,263 calibration articles with 106,131 proposed views, selected settings on 384 other papers and recorded the new decisions before using their evaluation labels. We kept both proposed views and the largest number of words fixed across matched comparisons. Different papers can still have different feasible proposals.

## 2. A learnable field and its meaning

Divide an offered extract into eight-word blocks, with a possibly shorter last one. The unit is a position in the **offer**, which itself can contain separated source quotations. For each block compute how much it could contribute alone. For a pair compute how much would be charged twice when measuring an interval including both. The training targets come from [ordered matches](WINDOWS.md) to the appropriate reference. Internal links within a block disappear when the display is coarsened. On a continuous sublist, subtract its internal links from its singleton masses. This exactly counts its ordered credit.

The learned model predicts the masses and in both directions predicts which credit transfers to another block. Reconcile each pair at the smaller of those predictions. A block cannot send or receive more mass than it has. It follows that credit is monotone as blocks are admitted. It remains a forecast, since the text of the reference is hidden. Incoming and outgoing totals can also be interpreted as expansion rates. For this class the predicted table is sufficient. Moving a block boundary or editing the offer can require new inference.

**Units.** The denominator is the sum of scoring tokens in the *final* offer and its reference. The numerator is twice the longest ordered match inside the current interval. At full display this is the usual ROUGE-L F1 on that offer. At an intermediate stop it is that stop's contribution to the final score. Recomputing the denominator for a smaller view answers a different question. Neither metric certifies truth.

## 3. Forecast quality and chosen summaries

The two paired fits have 53,132 parameters each, two fixed initializations, twelve epochs and a common encoder. Both learn the value of the whole candidate and its change relative to alternatives. Only one receives the exact internal measurements. Neither sees reference content, length or publication metadata at prediction. These costs are specific to the added model. The pre-existing source computations and earlier proposal graph are shared.

| Task | Proper intervals tested | Whole-score training, error | Path training, error | Same path fit with uniform credit | Same path fit with endpoint credit |
|---|---:|---:|---:|---:|---:|
| Short | 76,033 | 5.86 | 5.79 | 5.99 | **5.73** |
| Medium | 2,447,965 | 5.72 | **5.08** | 5.73 | 5.83 |
| Long | 13,739,569 | 3.18 | **2.08** | 3.21 | 3.52 |

Errors are mean absolute errors in contribution points, with the [specified averaging within paper](../experiments/subview_report.py). Scores at a very different final length need not have the same scale. In the long case the [paired reduction](../results/subview_error_diff_remaining.csv) is 1.10 points [1.03, 1.17]. The error of the *whole* long offer rose slightly from 3.81 to 3.94. The short case also shows that learning the entire response is sometimes unnecessary. [All error checks](../results/subview_error_remaining.csv).

The selected reader assigned 75% of its score to the earlier projected method and 25% to this new coherent score. The matched control used the same mixture with the pooled output of the path-trained network and gave greater importance to the shortest summary. The earlier rule, the unmodified readouts and the selector scores are all retained. The control was allowed the same extra labels. The comparisons between *selected* policies include these different weights.

| Selected reader or bound | 48 words | 112 words | 224 words | Mean |
|---|---:|---:|---:|---:|
| Earlier direct | 29.82 | 33.54 | 25.89 | 29.75 |
| Earlier projection | 29.64 | **33.64** | 25.86 | 29.72 |
| Matched new control | **30.17** | 33.42 | 25.84 | **29.81** |
| New interval field | 30.06 | 33.45 | 25.88 | 29.80 |
| Interval field without the earlier mix | 29.32 | 33.33 | 25.80 | 29.48 |
| Interval field allowed to restart at each width | 30.34 | 34.17 | 26.42 | 30.31 |
| Best feasible nested path with the references | 40.22 | 35.00 | 26.90 | 34.04 |
| Best free choices with the references | 40.95 | 36.84 | 28.51 | 35.43 |

**The primary test did not pass.** With 5,000 paired paper resamples and simultaneous 95% protection across three mean comparisons, the differences from the earlier direct, projected and matched readers were +0.05 [−0.13, +0.23], +0.08 [−0.08, +0.26] and −0.01 [−0.11, +0.09]. The interval reader also failed to improve at every level. The independent encoder's mean cosine was 0.7695, compared with 0.7705 for the matched control. The secondary nominal difference was −0.0010 [−0.0021, −0.00002]. These small differences do not support claiming a stronger semantic summary.

[Selection menu](../results/subview_selection.csv) · [Scores by level and group](../results/subview_summary_remaining.csv) · [Paired uncertainty](../results/subview_diff_remaining.csv) · [Independent representation](../results/subview_semantic_summary_remaining.csv) · [Representation intervals](../results/subview_semantic_diff_remaining.csv)

**Source effects.** Mean contribution scores at the medium task were 69.75 on 160 rule-validated targets, 22.58 on 503 language-model-generated targets and 32.12 on 256 without that metadata. These groups differ by provenance and content. Their large gap is one reason the earlier panel's 32.72 mean and the new 29.80 cannot measure a decline in the same system. On the earlier 1,044 the interval reader achieved 32.68, compared with 32.72 for the projection.

**Cost.** The [two path fits](../results/subview_fit.csv) took a total of 426.5 training seconds and the two whole-only fits 408.2. For the new papers, [feature assembly](../results/subview_read_remaining.csv) cost 9.67 seconds and the two paired treatments 10.09 and 10.29 seconds respectively over 77,337 proposed views. The [additional planning audit](../results/subview_planning_remaining.csv) records 1.01 seconds for the earlier reader step and 0.44 for the selection routine. These timings omit earlier source encoding, training and document generation. The [experiments](../experiments/subview_policy.py) evaluated multiple alternatives. They establish no end-to-end acceleration.

**Implication.** More accurate forecasts for sublists can help a reader who actually asks for sublists. A choice between already complete documents cannot necessarily exploit the additional information. The [navigation](ROUTE.md) and [whole quotation](QUOTES.md) tests put that claim to a direct test.
