# Can we compare each selected paragraph with the rest of the novel?

**In 0.500 ms per request we reproduced every top eight from a calculation taking 5.192 ms.** The 10.38× difference came from a formula for the book-wide score distribution. A simpler sparse reader using no such comparison took **0.248 ms** and completed 634 of 1,953 requests versus 646. The choice of scoring rule matters more than how fast we can evaluate one rule.

[Plan](../SPECTRUM.md) · [Queue design](../SPECTRUM-AUDIT.md) · [Cost comparison](../SPECTRUM-COST.md) · [Development results](SPECTRUM-PILOT.md) · [Derivation](../THEORY.md#495-compare-a-paragraph-with-the-entire-novel-without-scoring-every-row) · [Reproduction](../REPRODUCE.md#ei-retrieve-with-local-scores-and-whole-book-moments)

## One equation for a whole book

A question gives a direction. A book supplies vectors for all its paragraphs and the rates at which to damp different components of that direction. In the book's eigenbasis each coordinate solves $\dot z_i=-r_i z_i$. The solution is $z_i(t)=z_i(0)\exp(-r_i t)$. At any depth, the raw score of a paragraph is its dot product with $z(t)$.

Store the book's mean vector and covariance too. Now the mean score is $\mu^\top z(t)$ and the variance is $z(t)^\top C z(t)$. These formulas include **every paragraph**. Every score we actually inspect can be placed in the context of the whole novel, even when the remaining scores are never materialized. Global statistics do not give the addresses of the best matches. We used lexical and sparse terms to propose 128 addresses, then scored those. We did this at times 0, 16 and 256.

In the [independent numerical audit](../results/spectrum_test_checks.csv) the largest absolute difference in standardized score was below 0.00000076. The live scan evaluated all paragraph vectors to normalize the same 128 nominees. Using the stored moments gave the same eight passages, in order, for all 1,953 requests. This equivalence concerns the reranker with a **fixed candidate pool**. A separate [bound](../THEORY.md#496-what-could-unlimited-sampling-of-the-field-reveal) could not certify that the shortlist held the eight highest-scoring items for the auxiliary linear score on any request. Hindsight showed it did on 490.

## What came back on a new question?

The [service](../results/spectrum_test_calls.csv) took a raw question for a known title and returned eight actual UTF-8 passages in order. The clock includes tokenization and gathering their text. The 36 methods ran twice in opposite orders on one CPU thread, for 140,616 calls. All expected addresses [agreed with independent replay](../results/spectrum_test_parity.csv). These are retrievals. Generating an answer is additional work.

| Reader | Hit in 3 | Complete in 8 | Complete count | Four-source count | Warm ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Original full score | 83.14% | 33.37% | 626 | 1 | — | — |
| Original learned relative score | 86.79% | 36.65% | 691 | 3 | — | — |
| Earlier direct, 32 | 82.95% | 33.43% | 630 | 6 | 1.853 | 5.389 |
| Earlier pairs, 256 | 84.16% | 34.95% | 658 | 7 | 2.052 | 5.597 |
| **New sparse scorer** | **83.15%** | **33.70%** | **634** | **5** | **0.248** | **0.498** |
| Pairs with one static score | 83.45% | 34.15% | 644 | 6 | 0.420 | 0.696 |
| Three raw scores plus pairs | 83.82% | 34.16% | 643 | 4 | 0.496 | 0.779 |
| **Standardized with moments** | **83.62%** | **34.26%** | **646** | **5** | **0.500** | **0.787** |
| Same normalization with a whole-book scan | 83.62% | 34.26% | 646 | 5 | 5.192 | 22.166 |
| Score just the first 32 in sparse order | 83.62% | 34.36% | 648 | 6 | 0.435 | 0.724 |
| Calibrate and adapt on this queue | 83.62% | 34.26% | 646 | 5 | 0.555 | 0.859 |

[Rates](../results/spectrum_test_quality.csv) give equal weight to 19 works, grouping the two editions of the same book. Counts pool 1,953 requests, including 509 requiring four sources. The original two models are frozen references and were not timed in this run. Among the 1,890 requests excluding edition 37, the new sparse scorer and the standardized reader completed 614 and 625. The original relative scorer completed 669.

The largest limitation is [which candidates are nominated](../results/spectrum_test_ranking.csv). For the four-source task, only 95 requests could be completed from the expanded 128, compared with 68 for unexpanded lexical nominations. Even on those 95 possible requests, the standardized scorer completed just five. Evidence we could retrieve somewhere in a long list was mostly lost by the time the list was reduced to eight.

## Could a safety check reduce the bill?

We drew [128 indices with replacement](../results/spectrum_test_audit.csv), first choosing a work uniformly and then a question in it. The 123 distinct questions in that sample got the full 128 candidate scores before serving the remainder. For each draw we determined how large a stopping threshold was needed to keep every earlier exit safe for that request. We used the 126th ascending threshold including multiplicities. This procedure gives a [95% guarantee over the random audit](../THEORY.md#498-a-finite-queue-of-questions-can-calibrate-itself-without-answer-labels) that the work-weighted mismatch rate in this fixed queue is at most 5%. It requires the queue in advance and a frozen rule. It covers agreement with this reranker, including its mistakes.

* The main rule reproduced 1,925 of 1,953 ordered eights. Agreement giving equal weight to books was 98.45%. In [2,048 additional draws](../results/spectrum_test_repeats.csv), the mismatch rate exceeded 5% on 63 draws, 3.08%. One run reached 9.59%.
* A [fixed mixture](../results/spectrum_test_mixtures.csv) checking the same average of 43.87 candidates reproduced 98.73% of lists using two measured depths. Allowing all integer depths increased agreement to 99.14%. These mixtures use the observed distribution of the last required rank. The best fixed mixture matched the adaptive rule's agreement with just [38.82 checks](../results/spectrum_test_limits.csv). Perfect foresight of the last rank would need 13.89, allowing fractional ties.
* The adaptive rule used 66% fewer expensive scores, yet it took 0.555 ms, longer than 0.500 for all 128. It paid for an extra order, audits, repeated batches and stopping decisions. Scoring only the first 32 fixed candidates gave up exact agreement on 66 questions but gained two complete answers on balance.

## Did we meet the twofold goal?

Against the earlier direct service the warm ratio was **3.70×** with [simultaneous 95% limits](../results/spectrum_test_paired.csv) of [2.63, 5.13]. Against the direct scan for the same scores it was 10.38×. Against the fastest competitive sparse service it was **0.495×**. Relative to the full original, the hit and completion differences were +0.48 and +0.89 points. The adjusted lower limits across 51 comparisons were −3.40 and −1.06, both below the required −1. These measurements do not establish equal quality. The panel was used in earlier research.

| Time including setup in seconds | Earlier direct | New sparse | Standardized | Adaptive |
|---|---:|---:|---:|---:|
| Actual 1,953 calls, one pass | 27.96 | 15.42 | 27.03 | 27.16 |
| Projection at 10,000 calls across the collection | 42.85 | 17.42 | 31.06 | 31.62 |
| Projection at 10,000 per edition | 394.90 | 64.48 | 126.12 | 137.12 |

[Construction](../results/spectrum_test_inventory.csv) took 25.98 seconds for the standardized service and 14.91 seconds for sparse. The full stored payload including shared components was about 665 MB versus 350 MB. The [projections](../results/spectrum_test_volume.csv) scale service on the observed mix. They exclude training and generation. Even if the standardized reader could answer all subsequent questions for free, its present build cost alone exceeds half of 42.85 seconds. The useful engineering target is the **cost of the first search and the writer**, alongside better ways to retain complementary passages.
