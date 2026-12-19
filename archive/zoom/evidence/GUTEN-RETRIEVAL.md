# Find the evidence in an entire book

[Task](../GUTEN.md) · [Frozen choices](../GUTEN-RANK.md) · [All twenty rankings](../results/guten_retrieval.csv) · [Paired differences](../results/guten_differences.csv) · [Availability](../results/guten_targets.csv) · [Short views](GUTEN.md)

**A local field helped as a complementary signal.** On 100 books and 3,000 GutenQA questions the complete reader retrieved a passage containing the required quotation first on **2,001 questions**. The simpler field helped particularly when combined with other search methods. The best neural combination still added 161 successes on top of that. At rank twenty these two combinations found the phrase equally often.

## How we read a book

The input supplies the book's identity. We know neither the passage nor the question's answer. We index all 36,917 original passages across 12,083,122 whitespace words. Also divide them into 144,100 nonoverlapping cores of at most 96 words with up to 12 words of context on each side for scoring. Keep the original boundaries and the punctuation. Across 100 books each has 30 new questions.

For each query term let $d$ be the distance to the nearest occurrence of its stem at the current word. The law $u'(d)=-2u/(t+d)$ with $u(0)=1$ gives $u=(t/(t+d))^2$. Combine the 18-word and 72-word scales with weights 0.35 and 0.65 and weight each term by the square root of its rarity. Sum these scores plus the products of all **distinct pairs**. A long run of the same name contributes only once. The propagation is an analytic solution. A learned model does not have to draw it. The model enters in separate embeddings, reranking and answer evidence.

The four initial signals rank original passages and local regions by BM25 and BGE. A fifth contributes the local field maximum. Combine their ranks. Ask the neural models about 32 regions, including one in each of the top 20 passages. The full method combines initial ranks, two local rerankers, an original-passage reranker and a model predicting spans of likely answers. [All details and frozen model identifiers](../GUTEN-RANK.md#new-model-evaluations) were fixed before retrieving the marks. We stored the predictions before fitting any supervised reader on this collection. We evaluated these rankings last. See the [collector correction](../GUTEN-PARTITION.md) and [input receipts](../GUTEN-OBSERVATIONS.sha256).

## Complete phrase inside a single returned passage

| Frozen method | First hit | At 1 | At 20 | Mean words for first result |
|---|---:|---:|---:|---:|
| BM25 on original passages | 1,660 | 55.33% | 78.10% | 363 |
| BGE on original passages | 1,155 | 38.50% | 72.63% | 360 |
| Nearest-clue field | 1,668 | 55.60% | 78.10% | 373 |
| Four initial signals | 1,740 | 58.00% | 80.37% | 365 |
| Add the field | 1,840 | 61.33% | 80.47% | 363 |
| Rerank regions with Ettin | 1,923 | 64.10% | 80.47% | 364 |
| Initial ranks, MS MARCO and answer margin | 1,926 | 64.20% | 80.47% | 369 |
| Full combination | **2,001** | **66.70%** | **80.47%** | 363 |

Adding the field to the four initial signals gained **3.33 points** [2.60, 4.10]. The full combination gained **5.37** [3.97, 6.77] over these five signals and **2.50** [1.53, 3.50] over the cheaper neural alternative. These are paired 95% percentile intervals over 10,000 resamples of the 100 books, seed 120301. Other comparisons are descriptive. The extra pairwise products alone gained only 0.37 points [−0.03, +0.80] over summing the same term fields.

The full method recovered the phrase within the first two, five, ten and twenty on 2,224, 2,343, 2,391 and 2,414 questions. Returning 20 results required an average of **8,108 words**. The average first-hit discounted score at 20 was 0.739. The first-hit length penalty, counting zero for a miss and otherwise at most the phrase-to-passage length ratio, gave only 0.094. Showing so much material motivated testing [much smaller, expandable quotations](GUTEN.md).

The exact scoring rule matters. The [released scorer](../GUTEN.md) lowercases phrases and passages and asks about **substring containment in one passage**, without changing whitespace. On **526** questions no such match exists anywhere in the supplied passages. This caps measured success at 82.47%. We kept those questions in all denominators. Of the 2,474 that could be recovered, 60 were still missing at twenty. A different question, whether the passage used to generate the question was returned, gives 81.83% at one and 97.70% at twenty. Neither score measures answer correctness.

## Why this field can be evaluated sparsely

Between clue addresses the individual decays curve upward. A switch of nearest occurrence takes a maximum. Products of these positive log-convex functions are convex on the gap as well. A maximum occurs at an endpoint, so only term addresses and the ends of each region need attention. [Proof and counting argument](../THEORY.md#760-a-location-field-on-the-words-of-a-book).

For 4,323,000 region queries the [exact sweep](../results/guten_sampling.csv) examined 11,034,215 of 362,493,660 positions and matched every dense maximum and address. The measured kernel took **0.255 versus 5.374 seconds**, 21.10×. Including preparation and building the index reduced that to 1.30×. These figures exclude the neural models. Sampling every 96 words saved another 40 ms on the kernel but moved 1,083 top decisions in that calculation and reduced first-passage recall to 45.37%. A 16-word grid reached 54.23%, a four-word grid 55.43% and the exact calculation 55.60%.

## What can be compared outside the experiment

- [LumberChunker, Table 1](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4) reports 48.28% at one and 77.92% at twenty for the original system. We inherit the authors' LLM segmentation and use different retrievers. The difference cannot be attributed to the differential equation.
- [HiChunk, Table 3](https://aclanthology.org/2026.acl-long.1372.pdf#page=7) evaluates evidence under a 4,096-token context budget with different chunking, retrieval, packing and matching. That number has a different unit and definition from our passage recall and from the 48 to 224 word test. A ranking would require aligned inputs, score, budget and timing.

The questions were generated and curated, public texts may have been seen during pretraining, and the original segmentation is a shared upstream cost. There is no state-of-the-art or end-to-end speed claim here. [Reproduction](../REPRODUCE.md#iw-inspect-evidence-by-word-window-and-neural-input).
