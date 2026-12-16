# Can we borrow evidence from the questions a reader asked earlier?

**The record worked as a calculation. It added little to the answers we could support.** At 32 places, with or without a record, the new reader recovered all four sources in 49 of 480 cases. It took more than recording previous questions to protect the easier ones from losing their evidence.

[Question](../FLOCK.md) · [Training](../FLOCK-FIT.md) · [Operating points](../FLOCK-COMPARE.md) · [Proofs](../THEORY.md#541-what-the-next-question-can-learn-from-sixteen-numbers-per-location) · [Reproduction](../REPRODUCE.md#ev-a-short-record-of-passage-use)

## What should the record store?

Imagine a passage about a reunion. Someone has asked who was there. A second question asks about the same reunion and its consequences later in the book. Support for the first question may make the passage more useful for the second. But a set of independently written exercises might deliberately avoid using the same evidence twice.

On this [benchmark](https://aclanthology.org/2025.emnlp-main.1328.pdf#page=3), the 1,643 [training questions](../results/flock_counts.csv) needed 4,156 sources, of which 3,186 were distinct. Of those, 771 were used in more than one question. **None was used twice for the same number of required paragraphs within one book.** The proposed record assigns a probability to each subset of the four possible counts having used a specific address. Its 16 numbers are sufficient for this model, independent of the number of earlier requests. An ordinary popularity model uses just one number. We did not tell either predictor the true counts, questions that would arrive later, or whether any earlier prediction was right. The full-batch control sees the other questions, including the later ones.

The individual model combined 64 neural reviews, contextual and earlier scores at the 512 original nominees, and estimates of likely partners elsewhere in the book. We fitted it on [1,439,528 development pairs](../results/flock_test.csv), with 1,734 positives. Both it and the record need forecasts for every eligible candidate. The [four development folds](../results/flock_val.csv) were used to [choose parameters](../results/flock_grid.csv). Every model with adjustable attraction selected [a multiplier of two](../results/flock_choice.csv) per additional use. Outcomes below are exploratory on previously used books.

## Which questions were fully supported?

The [percentages](../results/flock_views.csv) give each of 19 books equal weight. The counts pool 1,861 gradeable requests, including 459 for a single source and 480 for four. A passage must match the address of a marked source. Budgeting by the number of candidates and budgeting by words are separate displays.

| Reader | All at 32 | One source at 32 | Four sources at 32 | All at 4,096 words | Four at 4,096 words |
|---|---:|---:|---:|---:|---:|
| Previous, Paid | 51.71% | 443 | 44 | 54.50% | 71 |
| [Incoming](RECIPROCAL.md) | 49.38% | 428 | 44 | 51.20% | 51 |
| Simple rank average | 51.98% | 442 | 47 | 53.68% | 63 |
| New single-question scorer | 51.38% | 440 | 49 | 54.18% | 64 |
| Popularity only | 50.67% | 440 | 48 | 54.13% | 64 |
| No repeat within class | 51.66% | 440 | 49 | 54.49% | 67 |
| **Both, online** | **51.07%** | **440** | **49** | **54.70%** | **69** |
| Both, full batch | 51.41% | 440 | 50 | 54.66% | 68 |

The targeted increase in four-source completion at 32 was five percentage points over Paid. We got 0.47 points with an individual 95% work interval of [−1.44, 2.25]. On four-source questions at 4,096 words online exceeded the individual scorer by 1.07 points, but the chosen length prices differ. The [common bootstrap band](../results/flock_effects.csv) includes zero for this contrast. There is no demonstrated gain from the history here.

## Can we protect the opening?

The earlier [shared schedule](EXTENT.md) gave some one-source questions just eight places. We guaranteed 96 per request before transferring any more to another request. In a separate variant we also kept **both** the first 32 new candidates and the first 64 of Paid within these 96. This protects concrete addresses. It cannot guarantee that even one of them is right.

| Method | Mean places | All complete | One-source count | Four-source count |
|---|---:|---:|---:|---:|
| Old Paid order | 512 | 79.34% | 450 | 269 |
| Earlier shared Incoming | 256 | 81.09% | 441 | 305 |
| Incoming with 96 guaranteed | 256 | 81.04% | 445 | 302 |
| Online with the old schedule | 256 | 80.21% | 446 | 300 |
| Online with 96 guaranteed | 256 | 80.16% | 447 | 297 |
| **Online retaining both openings** | **256** | **80.11%** | **447** | **297** |
| Single-question model retaining both | 256 | 80.05% | 447 | 296 |

The ranking change accounts for five of the six extra single-source successes between earlier shared Incoming and the new protected shelf. The 96-place minimum accounts for one further success in that sequence. The extra Paid opening retained particular addresses, with no further one-source gain at 256. The four-source difference between protected Online and the old 512 averaged +5.86 points across books, with a simultaneous 29-comparison interval of [0.71, 11.02]. Single-source completion was down 0.68 points with an individual interval of [−1.47, 0]. Overall fractional coverage was down 0.14 points. Thus we cannot certify that each quality loss stays within one point.

The [five observed rates](../results/flock_shelves.csv) include both groups' completion and coverage from the previous test and now single-source completion. With one point of tolerance on each, the first joint match was at [229 places](../results/flock_levels.csv) for protected Online and 230 for protected Single. Without tolerance it took **389** for protected Online and 295 for a uniform allocation of the same model without protection. Even at 512, Incoming found the same number of one-source answers as Paid but lost narrowly after equal weighting of books. All these comparisons are for candidate eligibility. For the new scorer we also consumed 124,992 previously computed neural reviews. The protection did not save those reviews.

## What was checked?

The [causal check](../results/flock_display.csv) found **zero changes across 2,073,588 probabilities** after dropping later questions. Reversing the stream in the full-batch comparison changed probability by at most $2.23\times10^{-16}$ across 4,168,417 locations. The conceptual online state for the largest test edition needs 620,032 bytes at eight bytes per coefficient, excluding all model scores and the underlying book. The experiment evaluates many variants in memory.

Numerically erasing one question by subtraction gave a maximum scaled coefficient error of $3.06\times10^{-7}$ or less on 80 probes with the actual scores, compared with less than $9\times10^{-16}$ for omitting it directly. With one nearly certain mark in a synthetic example it produced seven negative coefficients and an error above $5\times10^{10}$. We used only nonnegative products and sums for the published record. [Precision tests](../results/flock_precision.csv) · [Code](../native/flock.cpp)
