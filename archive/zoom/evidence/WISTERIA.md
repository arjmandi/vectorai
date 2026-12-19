# Can we compare a book reader to a published retrieval result?

[WISTERIA plan](../WISTERIA.md) · [LOTUS scoring check](../LOTUS.md) · [Scores](../results/wisteria_scores.csv) · [Paired changes](../results/wisteria_paired.csv) · [Scoring audit](../results/lotus_scores.csv)

**Adding the spatial field to the same four retrieval signals helped most at 512 tokens.** The gain there was 1.77 percentage points [1.13, 2.40] under the comparison pipeline and 2.43 [1.73, 3.17] for complete literal quotations. At the primary 4,096-token setting the gains were 0.40 [0.10, 0.73] and 0.47 [0.10, 0.87]. The costlier neural combination achieved higher coverage than either of those five-signal rankings.

These are exploratory results on the previously studied 100 books. For each of 3,000 questions use eight [frozen rankings](GUTEN-RETRIEVAL.md) at six identical **token** allowances. This is a retrieval test. The semantic zoom goal uses **word** allowances and requires a useful answer. We do not substitute one for the other.

## Keep the 3,000 contexts fixed

The [HiChunk paper, Table 3](https://aclanthology.org/2026.acl-long.1372.pdf#page=7) reports **65.53%** GutenQA evidence recall for HC200 with merging under both Qwen3 entries. We used the [released GutenQA passages](https://huggingface.co/datasets/LumberChunker/GutenQA/tree/5f0f6f10d92a819f8efac7c10c0c983033bbe430), matching the Qwen3 tokenizer and [prefix, separation and deduplication rules](https://github.com/TencentCloudADP/hichunk/blob/e0b258ed04038ff47cd434054e0391a7a57af88a/retrieval_algo.py#L15-L45). Our 12,083,122 whitespace words average 120,831 per book. [Their table](https://aclanthology.org/2026.acl-long.1372.pdf#page=13) gives 146,507. We have no evidence that preprocessing, segmentation, the supplied references or their original book text match exactly.

| Reader at 4,096 tokens | Comparison scoring | Exact quote | Same normalization on both sides |
|---|---:|---:|---:|
| BM25 | 52.20% | 74.47% | 81.30% |
| Dense retrieval | 45.67% | 64.43% | 70.67% |
| Spatial field alone | 52.53% | 74.57% | 81.40% |
| Four signals | 54.33% | 77.30% | 84.53% |
| Four signals plus field | 54.73% | 77.77% | 85.00% |
| Ettin | 55.07% | 78.47% | 85.67% |
| Smaller neural combination | 55.53% | 79.07% | 86.37% |
| Full neural combination | **55.70%** | **79.37%** | **86.63%** |

The 55.70% comparison score is 9.83 points below the published number. The two higher local scores apply different rules. None is a matched head-to-head result. A claim of general superiority would require common documents, references, allowed context and evaluator. Keep the 55.70% as the planned comparison.

## Why an exact answer can fail

The released evaluator [edits the evidence](https://github.com/TencentCloudADP/hichunk/blob/e0b258ed04038ff47cd434054e0391a7a57af88a/eval.py#L94-L97) before [normalizing both strings](https://github.com/TencentCloudADP/hichunk/blob/e0b258ed04038ff47cd434054e0391a7a57af88a/metrics.py#L165-L179). For example, take identical source and reference text `She left. He stayed.` The reference-only edit joins the sentences after the period. Deleting punctuation then gives `she lefthe stayed` on one side and `she left he stayed` on the other. The literal occurrence fails the comparison.

We [repacked the same requests independently](../src/lotus.py). All 100 book-level SHA-256 values matched for the 144,000 returned contexts. Only the scoring rule changed. On the full 4,096-token reader we obtained these numbers of hits out of 3,000.

| Scoring rule | Hits |
|---|---:|
| Comparison, period edit on the reference alone | 1,671 |
| Period edit on the returned text alone | 1,703 |
| Both sides edited | 2,546 |
| Neither side edited, otherwise identical normalization | 2,599 |
| Original literal quotation in one continuous source segment | 2,381 |

Of the 2,381 literal hits, 820 failed the comparison. Another 110 passed the comparison without a complete literal match. Removing the one-sided edit recovered all 820 and retained those 110. Across all widths and readers, every one of **25,992** literal successes missed under comparison scoring was recovered by omitting the edit. These are repeated measurements on the same questions. Do not treat them as 25,992 independent observations. This local counterfactual diagnoses an interaction with preprocessing. It does not show how the public authors prepared their original input.

## What survives the check?

| Tokens | Field added, comparison gain in points | Same question, literal gain |
|---:|---:|---:|
| 128 | +0.37 [0.03, 0.70] | +0.47 [0.10, 0.83] |
| 256 | +1.20 [0.67, 1.80] | +1.47 [0.93, 2.03] |
| 512 | +1.77 [1.13, 2.40] | +2.43 [1.73, 3.17] |
| 1,024 | +0.67 [0.17, 1.17] | +1.33 [0.70, 1.97] |
| 2,048 | +0.43 [0.00, 0.90] | +0.60 [0.07, 1.17] |
| 4,096 | +0.40 [0.10, 0.73] | +0.47 [0.10, 0.87] |

At the primary width, 18 gains and six losses gave the net 12. With ordinary normalization on both sides the gain was 0.47 [0.07, 0.90]. The full neural reader beat the smaller combination by **five** comparison hits, +0.17 [−0.10, 0.43], or **nine** literal hits, +0.30 [−0.03, 0.67]. These are paired percentile intervals from 10,000 resamples of whole books. Only the four-signal comparison at 4,096 was primary.

Every token budget was filled. The strict check excludes unfinished characters. One smaller-reader prefix ended in a partial character. No earlier text disappeared, and no cross-passage match changed the reported normalized decisions. The stored [book counts](../results/wisteria_books.csv), [paired changes under altered scoring](../results/lotus_comparisons.csv) and [second set of counts](../results/lotus_counts.csv) allow the two effects to be checked separately. For the inclusion argument, see [§916](../THEORY.md#916-when-a-literal-match-need-not-survive-scoring).
