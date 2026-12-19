# Can an oracle find better evidence anywhere in the book?

[Study plan](../IRONWOOD.md) · [Proof and construction](../THEORY.md#1040-how-much-of-a-nested-starting-path-must-change-to-cover-an-extra-phrase) · [Previous menu](DOGWOOD.md) · [Price curves](../results/ironwood_val_totals.csv) · [Direct comparison](../results/ironwood_val_pairs.csv) · [Thresholds](../results/ironwood_val_thresholds.csv)

**Only two additional hits, both at the largest screen, if the original words must stay.** An oracle given the whole book and the answer key could recover 198, 297 and 334 marked quotes from 480 development questions. The previous menu permitted 198, 297 and 332. No better retriever, numerical solver or language model can exceed these new source limits while preserving those same starting positions and satisfying the registered display rules.

The price below is how many words of the starting selection may be replaced at each width *before* showing anything. For example, a price of eight allows exchanging eight positions in the proposed 48-word set and up to eight in each later set. No expanded display may lose a single word of the revised path. The identity of the book, source coordinates, question and word budgets stay fixed.

| Condition, development only | 48 | 112 | 224 |
|---|---:|---:|---:|
| Original uncorrected coupled reader | 198 | 296 | 330 |
| Best direct counts among 43 choices | 198 | 300 | 336 |
| Restricted menu oracle, preserve original positions | 198 | 297 | 332 |
| Whole-book oracle, preserve original positions | 198 | 297 | 334 |
| Whole-book oracle, replace up to 4 | 199 | 298 | 334 |
| Replace up to 8 | 209 | 301 | 336 |
| Replace up to 16 | 223 | 313 | 344 |
| Replace up to 24 | 237 | 321 | 351 |
| Replace up to 32 | 256 | 337 | 359 |
| Replace up to 48 | 283 | 354 | 367 |
| Whole-book oracle, no limit on changes to the draft | 285 | 386 | 390 |

## How large must a change be?

Across all integer prices, six was the smallest price at which a perfect selector could match or exceed all three direct counts. In 10,000 paired book resamples with the direct winners reselected, the central 95% of these thresholds was 6 to 20. This is a feasibility test. A trained policy can still fail at any price.

The oracle itself was unable to establish strictly positive adjusted lower limits at all three widths and the mean for any registered price through 24. At 24, the adjusted 224-word lower limit was zero. At 32 the oracle limits were +6.88, +3.75, +1.04 and +4.38 points. These are exploratory upper bounds for the given 480 questions. They give no evidence of a gain for an actual reader. At a fixed price a single path can attain the three bounds for a question by choosing a witness for its earliest achievable hit. The three counts may require different direct methods for comparison.

## What makes the calculation exact?

Given one possible occurrence of a phrase, determine which full cue-bearing sentences must come with it. For each of the remaining indivisible sentences there are at most four times to start showing it, including never. Retain one witness per distinct triple of omitted word counts. The remaining one-word decisions have an exact backward solution. The [implementation](../src/ironwood.py) reconstructs the choices, tests all word allowances and every expansion, and verifies hits by addresses and the text the reader would see. A separate [exhaustive test](../tests/test_ironwood.py) tries every release time on small examples.

All seven starting policies and the separate unprotected diagnostic are retained in the [numeric archive](../results/ironwood_val_book.npz). The 480-question denominator includes every missing target. The analysis above fixes original word positions. If another passage contains the same text, literal protection could have more room. Human understanding and correctness of a summary still require their own tests.
