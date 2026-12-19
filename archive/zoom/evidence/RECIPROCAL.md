# The field finds missing passages when the candidate pool is large

**On 480 four-source questions, the original set of 512 candidates contained every required paragraph for 269. A new search with the same number of slots raised this to 390. A simpler use of the same links got 394.** Only 44 of the 480 were complete when the new field had to choose 32 passages. Improving what the reader *could* find and improving what it *shows* are different problems.

[Scientific question](../RECIPROCAL.md) · [Learning](../RECIPROCAL-FIT.md) · [Comparison](../RECIPROCAL-COMPARE.md) · [Proofs §§535–537](../THEORY.md#535-the-chance-of-a-second-source-gives-a-reversible-edge) · [Intermediate widths](BREADTH.md) · [Reproduction](../REPRODUCE.md#et-predicting-a-link-from-each-end)

## Why try the rest of the book?

Among 428 four-source training questions, the author's initial subject appeared in a median of 263 paragraphs of the book. If we also required the second linking term, the median fell to 15. With the third term in place of the second, it was 11. The author selected these terms when assembling the question. A reader cannot ask for these hidden clues. We gave the model the question, the edition and the earlier scores, and trained it to estimate conditional relevance. [Training-only counts](../results/reciprocal_terms.csv) · [How questions were written](https://aclanthology.org/2025.emnlp-main.1328.pdf#page=3)

The direct model predicts relevance at every eligible paragraph. The link model asks a more specific question. **If a particular paragraph is needed, how likely is this other paragraph to be a randomly chosen partner?** Consider these predictions in both directions. If the second paragraph is often needed when the first is needed, but the reverse rarely holds, then the second paragraph should be more common in the relevant set. The ratio of the two conditional probabilities gives the ratio of the marginal probabilities under a correct forecast. This holds even when we do not know how many paragraphs are needed.

We connect the first eight eligible landmarks to **every** other eligible paragraph. Gradient reconciles differences in log relevance by minimizing a quadratic energy. Flow moves probability along the estimated links with a term pulling back toward the direct estimate. Incoming simply adds weighted support from neighbors once. Separate removes the shared-word features. All three fitted models use [the same 16 training editions](../results/reciprocal_examples.csv), with 132,015 training rows for the marginal predictor and 136,688 directed examples for the two conditional predictors. [Fits](../results/reciprocal_fits.csv) · [Development choices](../results/reciprocal_selected.csv)

The reader receives the title. It considers every paragraph of at least 30 words, following a published filtering rule for this benchmark. All marked locations needed by the 1,861 gradeable requests had eligible copies. The [full accounting](../results/reciprocal_cohorts.csv) includes 1,953 requests over 20 editions. It retains the 29 unmapped requests and an overlapping edition in a separate analysis. Three mapped requests allow alternate copies. Work-averaged percentages weight each of 19 books equally. Raw counts give each request one vote, so percentages need not match a ratio of counts.

## Resolution of the candidate set

| Method | Complete at 32, all mapped | Four sources at 32 | Complete at 512, all mapped | Four sources at 512 |
|---|---:|---:|---:|---:|
| Original | 48.45% | 39 / 480 | 79.34% | 269 / 480 |
| Larger contextual encoder on original pool | 50.10% | 45 | 79.34% | 269 |
| Earlier reader with 64 paid reviews | **51.71%** | 44 | 79.34% | 269 |
| Direct over eligible paragraphs | 48.49% | 41 | 86.23% | 364 |
| Separate, no joint word features | 48.72% | 41 | 86.09% | 355 |
| Smooth, zero log difference targets | 48.88% | **46** | 90.09% | 386 |
| **Gradient** | **49.19%** | **44** | **90.12%** | **390** |
| One diagonal step | 49.37% | 44 | 90.18% | 394 |
| Flow | 49.53% | 45 | 90.13% | 390 |
| Incoming, one addition | 49.38% | 44 | **90.41%** | **394** |

[All ranks and displays](../results/reciprocal_scores.csv) · [By book](../results/reciprocal_works.csv) · [Paired uncertainty](../results/reciprocal_effects.csv)

At the planned 32 positions, Gradient gained 14 and lost nine four-source cases against the original. The work-averaged difference was +1.01 percentage points [−3.13, +4.70] with 16-way adjustment. The five-point target failed. On all mapped requests it trailed the earlier 64-review reader by 2.52 points [−4.67, −0.35]. No outside passage reached the first 32 of Gradient. The improvement at this depth came entirely from reordering the old proposals.

At 512, Gradient found all required sources for 1,679 questions. It recovered **243 of 394** complete sets previously impossible, losing 31 previously complete sets. Among the 211 previously impossible four-source cases it recovered 134 and lost 13 of the other 269. On all 509 four-source arrivals, including the extra edition and alignment failures, the count rose from 279 to 403. The [width analysis](BREADTH.md) evaluates the contribution of the 30-word rule and the much simpler Incoming control. A large gain at 512 over a restricted candidate list is real here. We have no reason to credit the iterative solution for all of that gain.

## How much survived a word budget?

Each expansion keeps the earlier passages. Every new excerpt is a whole source paragraph. Direct and Gradient price the number of words on the eight development titles. The paid comparison retains its earlier word price. We did not optimize the price of an individual request on its evaluation answers.

| Locked words | Gradient complete | Gradient coverage | Earlier paid complete | Earlier paid coverage |
|---:|---:|---:|---:|---:|
| 128 | 14.06% | 27.60% | 15.92% | 30.38% |
| 512 | 31.27% | 54.08% | 34.19% | 58.18% |
| 1,024 | 37.69% | 61.83% | 40.48% | 64.77% |
| 4,096 | 51.35% | 75.10% | 54.50% | 77.04% |

At 4,096 words the field averaged 45.3 paragraphs. The paid choice averaged 57.4. Gradient achieved only one complete answer using an address outside the old 512. The gap to Paid was −3.15 points [−4.78, −1.28]. The four-source counts were 50 versus 71. A fresh independent 1,024-word display reached 38.31% complete, versus 41.72% for Paid and [43.17% for the previous contextual reader with 96 reviews](SWIFT.md). Those earlier neural readers have separate costs.

## What was computed?

On [the development books](../results/reciprocal_val_read.csv) we considered 1,504,697 eligible question–paragraph combinations. The [evaluation books](../results/reciprocal_test_read.csv) added 4,168,417, with **66,554,056 directed links** evaluated under both conditional models. The eight-landmark choice made a model of every pair unnecessary. Observing both models and the direct predictor took 161.39 seconds of elapsed time over the 20 test editions under shared load, after the earlier scores were available. Creating and checking all 14 sets of displays took a further 13.48 seconds before serialization. This is a research panel carrying several competing methods. It does not time a stand-alone deployment.

The [elimination solver](../src/reciprocal.py) reduces each equation to a system of eight unknowns, followed by one pass to restore all remaining scores. The largest estimated residual bounds were $1.17\times10^{-13}$ for log relevance and $1.19\times10^{-13}$ for total absolute transferred mass error. The first diagonal step could still be off by 0.619 in log relevance. Yet it also found four more complete four-source groups at 512. The main obstacle here is separating the necessary passage from plausible alternatives, especially when only a few fit. [Numerical audit](../results/reciprocal_precision.csv) · [Frozen menus](../results/reciprocal_display.csv)

These results concern evidence in one book-question benchmark which uses a particular rule to write its questions. Other studies in this project used the same books. They do not prove that the linked passages answer a human's question, or that a user could read hundreds of proposals.
