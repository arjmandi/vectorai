# Can we replace retrieval embeddings with states from the answer reader?

**The first eight addresses contained the correct paragraph on 9,029 of 9,498 questions.** The previous retriever found 9,213. The difference was −1.94 points [−2.57, −1.45] against the best direct comparison. The new reader secured 73 hits missed by the old one but lost 257 in exchange. Its search is accurate enough in principle for the 2,048-request source floor. Actually choosing those sources and returning the right words remain open.

[Question](../TAMARIND.md) · [Reader inputs](TAMARIND-READ.md) · [Search plan](../TAMARIND-SEARCH.md) · [Proof](../THEORY.md#1020-an-exact-training-flow-that-reverses-the-order-of-reuse) · [All results](../results/tamarind_check_summary.csv) · [Paired comparisons](../results/tamarind_paired.csv)

## How did the question become a search key?

The same frozen answer model processes a paragraph once without a real question, and a question once without any paragraph. At each of five depths the estimate is either a simple average of contextual token vectors or an average weighted by the rarity of the wordpieces. Keep all characters and addresses in a separate source record. A matrix transforms the question vector. Its dot products with the independently produced paragraph vectors score the addresses. Combine these scores with a sparse word search when specified.

On 37,273 questions and 8,248 paragraphs from 192 fitting articles, train this matrix to match the earlier retrieval model, the human sources or their combination. A linear differential equation moves from the original dot product toward the regularized regression. Different times regularize different directions of the signal. The [solution](../results/tamarind_solver.csv) is precomputed once for each fit. At query time the same matrix can be applied directly. No score matrix from a previous user request is required.

[Development](../results/tamarind_choice.csv) chose the sixth-layer rarity-weighted representation fitted to both targets, with time 3 in the chosen units and BM25 weight 0.72. This same choice won among the 72 proposed sixth-layer rules and all 360 proposed rules. On the 9,792 development questions it got 9,360 addresses into the first eight, against 9,365 with direct embedding prediction and 9,535 with the previous trained prior. All payloads and rankings were produced twice before grading each block. There were 636 policies, including 276 direct controls.

## Retrieval on 48 comparison articles

The columns are the percentages of **all 9,498 questions** whose annotated source is among the first $k$ addresses. Keep all 22 excess occurrences of repeated question strings and all 13 truncated comparison paragraphs. These are familiar SQuAD training articles, not independent evidence about generalization to a new domain.

| Rule | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 76.10 | 84.53 | 89.60 | 93.28 | 95.50 | 96.50 |
| BGE vectors alone | 68.75 | 79.68 | 87.29 | 92.57 | 95.59 | 96.88 |
| New sixth-layer matrix alone | 36.54 | 47.65 | 58.55 | 68.54 | 77.54 | 82.22 |
| Same features, centered cosine plus BM25 | 75.59 | 84.81 | 90.29 | 93.83 | 96.24 | 97.17 |
| **New sixth-layer matrix plus BM25** | **77.13** | **86.31** | **91.65** | **95.06** | **97.30** | **98.04** |
| Same inputs, stationary fit plus BM25 | 77.16 | 86.19 | 91.62 | 95.18 | 97.34 | 98.03 |
| Separate sixth-layer regressions plus BM25 | 77.73 | 86.25 | 91.84 | 95.21 | 97.19 | 97.93 |
| Ninth-layer stationary fit plus BM25 | 77.27 | 86.30 | 91.71 | 95.31 | 97.33 | 98.08 |
| Earlier dense and lexical hybrid | 82.01 | 89.78 | 94.27 | 96.90 | 98.40 | 98.91 |
| Earlier trained prior | 82.11 | 90.15 | 94.57 | 97.00 | 98.39 | 98.89 |

The improvement through eight over BM25 was +1.78 points [1.12, 2.46]. Compared with the selected sixth-layer regression the difference was −0.15 [−0.45, +0.17]. Reselecting the strongest of 54 direct sixth-layer rules on each draw changed that interval to [−0.49, −0.02]. Against the full direct set the largest loss was at one, −4.98 [−5.75, −4.35]. These paired 95% limits resample whole articles 10,000 times and preserve the original question counts per selected article. None of the gains against BM25 isolates the field from the paired training or the dense features.

## How many more mistakes can the next stage afford?

On the [historical second queue](CASHEW.md), the reference got 1,889 of 2,048 source addresses right. The one-point floor requires at least 1,869. A downstream answer lying in the first eight can at best be correct whenever retrieval succeeded. A nonnegative margin below is the number of such successes a subsequent chooser could lose.

| Search | Reachable | Remaining mistakes at strict quality | Remaining at one point |
|---|---:|---:|---:|
| New sixth-layer matrix alone | 1,416 | −473 | −453 |
| BM25 | 1,931 | 42 | 62 |
| **New sixth-layer matrix plus BM25** | **1,957** | **68** | **88** |
| Selected sixth-layer regression plus BM25 | 1,958 | 69 | 89 |
| Earlier trained prior | 1,996 | 107 | 127 |

The matrix alone cannot meet this queue's source requirement, even with access to the true answers after retrieval. The hybrid would have to choose correctly on at least 1,889 of 1,957 available cases, or 96.53%, for strict quality. The old and new top-eight sets together reach 2,008 cases. That union may use extra sources and requires both systems. It does not get the same eight-address budget.

## Numerical and service limits

All ten [sets of parameters](../results/tamarind_fit.csv) reproduced on a new fit. Across the 30 spectral cases the maximum relative stationary residual was below $5.6\times10^{-15}$. Applying the separate spectral factors on the audited rows differed from applying the stored matrix by less than $9.4\times10^{-15}$. Tiny explicit training tables, matrix exponentials, cutoff ties and batched source-independent rankings have separate unit tests. The second complete [ungraded search](../results/tamarind_check_ranking.csv) reproduced all 636 rankings. These checks cover arithmetic and provenance only.

The early layers could be available for subsequent interaction. The search trials did not time a new query service, execute that interaction or include a deployed cache of contextual tokens. Retain the cheaper direct fit and the old trained prior, and test whether the original representation can distinguish the true source among the first eight. Any proposed service must pay for its own writer, search, scoring, answer prediction and source validation.
