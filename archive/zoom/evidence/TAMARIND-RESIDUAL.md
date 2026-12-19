# Can training against the search engine close the retrieval gap?

**No on these 9,498 questions.** The trained correction found 149 more addresses than BM25 in eight tries. A direct fit to the same reader states found 33 more than the correction. The earlier trained retriever found 204 more. Retain the earlier retriever for measured service comparisons.

[Question and plan](../TAMARIND-RESIDUAL.md) · [Loss and proof](../THEORY.md#1025-learning-only-the-search-score-left-unresolved-by-a-prior) · [Earlier experiment](TAMARIND.md) · [All 864 settings](../results/tamarind_residual_check_summary.csv) · [Intervals](../results/tamarind_residual_paired.csv)

## What was different?

The earlier method estimates one association at a time. Here the answer reader competes against every paragraph in the same collection. During training it sees how much support the ordinary word search gives the correct address. It should then learn to concentrate on precisely the distinctions word search misses. [CLEAR](https://arxiv.org/abs/2004.13969) previously explored complementary dense and lexical retrieval. Our question concerns reusing an existing answer reader for this task.

We fit two representations, three training targets and two conditions on 37,273 questions in four collections. A second process replicated the [12 fits](../results/tamarind_residual_loss.csv), including the [saved parameter digests](../results/tamarind_residual_models.csv). We tried three training durations, six ways to score the resulting keys, and untrained controls. [Development selection](../results/tamarind_residual_choice.csv) chose the same head from the primary 18 and from all 108 residual settings. It combines source labels and teacher predictions after one pass over the questions. Its top eight included 9,324 of 9,792 correct sources. The chosen ordinary training control got 9,342.

## Comparison on the original 48 articles

Counts are sources reached through rank eight. Intervals are in percentage points for the proposed correction minus that control. Each of 10,000 paired draws resamples whole articles and reselects the best control in each pool.

| Control | Sources found | Difference and paired 95% interval |
|---|---:|---:|
| Proposed correction | 9,009 | — |
| Word search | 8,860 | +1.57 [1.08, 2.07] |
| Ordinary fit chosen on development | 8,997 | +0.13 [−0.16, 0.43] |
| Same features, target type, duration and serving weights | 9,042 | −0.35 [−0.54, −0.15] |
| Best of 120 new ordinary controls | 9,043 | −0.36 [−0.63, −0.19] |
| Earlier sixth-layer choice | 9,029 | −0.21 [−0.61, 0.20] |
| Best of all 756 direct controls | 9,213 | −2.15 [−2.79, −1.58] |

The matched control drops the lexical contribution in **both** the student and teacher training logits. The combination at serving time is identical. This contrast tests the training package. It does not isolate a change to the student alone. Even selecting the strongest of the 108 residual settings on the comparison answers after the fact would reach just 9,013 sources. The deficits against direct controls persist at ranks one, two, four, sixteen and twenty-four. At rank eight the proposed correction reaches 71 addresses missed by the earlier trained prior while giving up 275 others.

On the repeated 2,048-request queue the proposed head reaches 1,959, the matched control 1,966 and the prior 1,996. Even perfect source selection from those eight could lose only 70 more proposed hits at the strict floor, or 90 at one point of tolerance. Rank one reaches just 1,639. Neither the quality of the words returned nor time for the complete service is measured here. This follow-up on familiar articles is exploratory.

## Reproduction note

Before scoring the first development block, an order assertion caught a mismatch. The emitter grouped two identity controls with their respective trained heads, while the declared list began with both identity controls together. The staging array contained no scores. We corrected the emitter to the original order, added an [order test](../tests/test_tamarind_routes.py) and resealed the [affected code](../TAMARIND-ROUTES-CORE.sha256) before scoring. The earlier emitter digest was `c2645bdbe801e5aa3725f169e92074a13b5aef905322f9bc450109cc9619fde9`. No fit or choice rule changed. The [development](../results/tamarind_residual_tune_summary.csv) and [comparison](../results/tamarind_residual_check_rank.csv) rankings were reconstructed separately before each label pass. The public article tables support paired replay without distributing the text.
