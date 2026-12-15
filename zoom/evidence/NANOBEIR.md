# Do the book readers transfer to public search?

**The frozen word-pair feature did not improve the direct reader on these tasks.** On 13 English retrieval collections, its mean nDCG@10 was 58.33 versus 59.31. A handoff to a contextual reader was useful. Paying for an adaptive number of reviews before sorting by our fitted probabilities lost ground to the best mixture of fixed review depths.

[Transfer protocol](../NANOBEIR.md) · [Input and fusion rules](../NANOBEIR-RULES.md) · [Released dataset](https://huggingface.co/datasets/sentence-transformers/NanoBEIR-en) · [Evaluator background](https://www.sbert.net/docs/package_reference/sentence_transformer/evaluation.html#nanobeirevaluator)

## One corpus for each question

Use the supplied collection and document text. There are 649 usable queries, 5,563 relevance labels and seven labels on empty texts. None of those queries was removed. Give every task equal weight after averaging its queries. nDCG@10 gives more credit to earlier relevant items and divides by the best possible result for the query. All figures below are on a 0 to 100 scale. The full scorer returns 100 results per question. This is retrieval, without generation or an answer key during search.

| Search method | nDCG@10 | Reciprocal rank at 10 | Recall at 100 |
|---|---:|---:|---:|
| Supplied BM25 order | 57.43 | 63.13 | 81.22 |
| Independent lexical index | 54.91 | 60.39 | 79.14 |
| Bekko full width | 53.71 | 59.15 | 85.24 |
| Shimmer | 58.28 | 63.62 | 81.73 |
| Frozen book features, direct | 59.31 | 65.18 | 82.59 |
| Frozen book features, distance | 59.33 | 65.32 | 81.61 |
| Frozen book features, pairs | 58.33 | 64.65 | 82.86 |
| BGE-small with query instruction | 62.67 | 69.43 | 85.53 |
| Contextual and static book features, pairs | 63.18 | 69.30 | 84.72 |
| Static fusion, 32M checks 32 | 67.23 | 74.02 | 85.35 |
| Hybrid fusion, 32M checks 16 | 67.45 | 74.91 | 86.51 |

The [raw results](../results/nano.csv) separate macro and pooled scores. The measured 53.71 reproduces the figure for the [Bekko model card](https://huggingface.co/hotchpotch/bekko-static-embedding-v1) at its reported precision. The [two primary contrasts](../results/nano_diff.csv) for the frozen pair reader were −0.98 points [−2.18, +0.01] against direct and −1.00 [−2.27, +0.17] against distance, with simultaneous intervals. A small benchmark and many alternative feature combinations make the best row a poor basis for a record claim.

The [component times](../results/nano_cost.csv) also change the comparison. The pair method took 68.08 seconds to build and 1.07 to search the full set of tasks. Direct took 63.03 and 0.87. Shimmer took 21.27 and 0.27. BGE took 1,592.42 and 5.27 on the CPU. Reranking adds further work. For the common static list, the [32M reader](../results/nano_review.csv) took 312.7 seconds of forward computation over 20,768 pairs. The [400M reader](../results/nano_large.csv) took 5,508.3. Neither figure includes the search, tokenization or model loading.

## Does directing the next review pay?

[Plan](../NANO-PURCHASE.md) · [Discounted relevance model](../THEORY.md#190-discounted-relevance-as-a-marked-location-problem) · [32M effects](../results/nano_purchase_static_diff.csv) · [400M effects](../results/nano_purchase_large_diff.csv)

The new controller uses the other twelve tasks for fitting on each held-out task, after the earlier transfer results were known. It starts with four checks on every query. It chooses 4, 8, 16, 24 or 32 in total under a hard mean of eight within each queue. The final order of the first 32 passages can be computed either from the estimated probability of a relevant source or from the raw reranker within the paid prefix. Use the same initial proposals and actual raw scores.

| Macro nDCG@10 | 32M | 400M |
|---|---:|---:|
| Adaptive, final probability order | 62.67 | 62.81 |
| Without the first replies for ordering purchases | 62.30 | 62.56 |
| Expected score from reassigning the same counts | 62.18 | 62.35 |
| Best static mixture at eight checks | **64.05** | **65.06** |
| Same adaptive purchases, raw order | 64.74 | 65.93 |
| Raw fixed at 32 | 67.23 | 69.47 |

The preselected probability order lost **1.38 points** [−3.79, +0.02] with the smaller reader. With the larger one it lost **2.25** [−5.41, −0.33]. At the same purchases, raw ordering gained back 2.07 and 3.12 points. Against the best fixed mixture its intervals still crossed zero. The [ordering diagnostic](../NANO-ORDER.md) and [two-reader cascade](../results/nano_cascade_macro.csv) are follow-ups. A benefit over a permutation can coexist with a loss to the stronger static control.

Numerical refinement did reproduce the intended model. With 16 response bins and one step the [32M calculation](../results/nano_purchase_static_mesh.csv) changed 135 purchasing decisions and 86 first-place results relative to the analytic calculation. At 256 steps it changed no purchases, but 23 lists differed below the first rank. At 1,048,576 steps every list agreed. This resolves the numerical question while leaving the ordering error.

## Why this is not a leaderboard comparison

The [Ettin release](https://huggingface.co/blog/ettin-reranker) reports 71.93 for the 400M model in its own setup and explains that NanoBEIR guided checkpoint selection. The same model scored 69.47 when we gave it our 32 static proposals with our input and ordering rules. Candidate lists, length caps, training exposure and selection differ. The relevant comparison here is within the matched lists. We make no claim of unexposed evaluation for a public checkpoint, independent replication of the vendor's complete protocol or a general advantage over current retrieval methods.
