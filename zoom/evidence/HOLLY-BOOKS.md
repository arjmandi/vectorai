# Does finer resolution pay for its own construction?

[Plan](../HOLLY-BOOKS.md) · [Proof of the direct sweep](../THEORY.md#1052-a-direct-calculation-that-evaluates-each-requested-interval-once) · [Search verification](HOLLY-PATH.md) · [Direct costs](../results/holly_test_controls.csv) · [All grid costs](../results/holly_test_strategies.csv) · [Second run](../results/holly_test_replay.csv)

**Finer grids settled many more decisions, yet the direct calculation finished first.** For 1,800 questions on 60 familiar books, we computed how much forecast probability each proposed display would cover. Both methods selected the same best set of nested displays, including ties. One measured all requested intervals together. The other built a grid, bounded differences and refined only enough to settle the decision.

| Primary forecast | Paths certified without further measurements | Extra runs measured | Placement seconds | Repeat seconds |
|---|---:|---:|---:|---:|
| Direct sweep over the union of requested regions | — | — | **0.608** | **0.573** |
| Direct, accumulate each run separately | — | — | 3.093 | 2.987 |
| Adaptive, no grid | 0 | 210,837 | 2.990 | 2.888 |
| One cell per passage | 9 | 36,462 | 9.446 | 5.843 |
| 224 words per cell | 16 | 30,844 | 8.951 | 5.467 |
| 56 words | 161 | 16,499 | 8.782 | 5.320 |
| 14 words | 991 | 4,695 | 8.311 | 5.337 |
| 2 words | 1,765 | 79 | 8.555 | 5.305 |
| 1 word | 1,800 | 0 | 8.617 | 5.709 |

Grid rows use the ordered bounds with shared runs canceled. At one word the ordered calculation alone suffices. Across 1,800 questions, a grid build visits 558,253,247 possible intervals. The direct sweep visits **75,724,895**, once each. At two words, computing the grid itself cost 8.405 and 5.178 seconds. The 79 later measurements added 172,465 interval evaluations in total. Common-run cancellation reduced those measurements from 542. In aggregate, two-word grids had 420,425,986 entries and allocated 763,461,634 slots including padding, compared with 14,321,264 original coefficients. These counts sum across requests and do not measure peak memory.

## How much did better numerical decisions help the reader?

| Marked phrase fully present | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Unrefined lower estimates at 224 words per cell | 733 | 1,108 | 1,269 |
| Exact forecast, via any certified grid | 735 | 1,110 | 1,271 |
| Same forecast, direct | 735 | 1,110 | 1,271 |
| Strongest eligible alternative by width | 790 | 1,157 | 1,305 |

[Scores](../results/holly_test_scores.csv) show no loss of earlier positions and no broken protected cue sentence for the exact primary. Other sentences can be partial. At the coarser scale, gains and losses at 48 words were seven and nine relative to the exact decision. The exact primary beat the two other exact forecasts by +0.26 percentage points on average [−0.22, +0.69]. Against 23,470 eligible comparisons, it trailed by 2.52 points [−3.61, −1.85]. [Paired draws](../results/holly_test_paired.csv) reselect the strongest comparator at each width in 10,000 book resamples. All 1,800 questions count. This is an exploratory evaluation.

## What was timed?

The comparison begins with the **same forecast parameters and same display menu**. Each grid pays for building its record, bounding, searching and buying extra measurements. Both methods additionally require normalization (3.511 and 3.611 seconds for this head) and shared setup (0.031 and 0.030 seconds). The [joint run](../results/holly_test_placed.csv) across three heads also spent 33.46 seconds loading inputs, 44.26 predicting, 8.96 preparing proposals and 14.34 verifying input records. Its second run spent 31.51, 41.17, 9.58 and 14.49 seconds on those steps. This experiment ran alongside other jobs. The rows measure placement alone. Neither includes obtaining all the original neural features, retrieving five passages or creating all 1,200 proposals. Neither establishes a total service speedup.

An implementation check initially expected the same retained probability from a normalizer with no ranked list and a ranked run. The former retains zero by construction. The corrected [check](../experiments/holly_books.py) requires exactly zero there, verifies the explicit ranked probability sum in the other, matches the remaining columns and checks the sealed ranked record. A second construction matched all decisions. The independent Python placement and later grading also agreed.

This grid integrates a **question-specific probability distribution over word intervals**. It is not the learned generator of a book's differential field. It demonstrates a cost of resolution and a limit on its utility for a fixed decision, without testing the entire original mechanism.
