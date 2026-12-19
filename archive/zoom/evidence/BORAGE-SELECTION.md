# Can training on positive examples improve reading with distractors?

[Reader training](CUMIN.md) · [Full-page comparison](../BORAGE.md) · [Paired checks](../BORAGE-PAIR.md) · [Original task](CARAWAY.md) · [Reproduction](../REPRODUCE.md)

**Yes on the 887 pages used to choose thresholds.** The same answer rule gained 6.22 points in exact short-answer F1 after training. The best direct answer rule still scored slightly higher. These are exploratory selection results. They cannot establish a test gain or isolate a benefit of the equation.

## What moved

We offered the two readers the same retrieved candidates, token coordinates and question. Each used its own neural scores, refitted decisions and refusal thresholds. Neither received a marked passage at inference. The 887 pages had one annotation each, including 305 with a literal text answer and nine with a verdict. The counts below show where one acceptable complete answer was still available. They are opportunities across all retrieved candidates, before asking the system to identify the right one.

| Stage | Original | Trained |
|---|---:|---:|
| A retrieved parent contains the answer | 294 | 294 |
| A retained neural crop contains it | 279 | 279 |
| The allowable endpoint pairs can express it | 249 | 249 |
| In the first ranked span of some candidate | 96 | 145 |
| In the first six of some candidate | 172 | 206 |
| Anywhere in the supplied answer sets | 178 | 209 |
| Of those, complete multi-part answers | 6 | 3 |

The readers recovered different subsets. In particular, the number of available multi-part answers fell. That matters for zoom because adding words around a single position need not recover a second part.

[Original opportunities](../results/chervil_val_qa_supply.csv) · [Trained opportunities](../results/borage_val_qa_supply.csv)

## What reached the user

Keep `field_half` for the answer and `average_half_mixed_keep` for the screen in both systems. Display coverage counts a complete reference at its source positions, regardless of which pointer the reader chose. A correct pointer is a separate outcome. The last column allows a different winning direct rule at each width.

| Outcome | Original | Trained | Paired change in points, 95% interval | Best direct |
|---|---:|---:|---:|---:|
| Long answer F1 | 41.72 | 47.62 | +5.90 [2.38, 9.47] | 47.69 |
| Short answer F1 | 21.14 | 27.35 | +6.22 [1.47, 10.90] | 27.66 |
| 48 words, complete answers | 151 | 173 | +2.48 [1.11, 3.91] | 194 |
| 112 words | 176 | 197 | +2.37 [1.02, 3.73] | 216 |
| 224 words | 203 | 216 | +1.47 [0.45, 2.49] | 244 |

At the original settings the mean display gain over the old reader was +2.10 [1.14, 3.10] points. The gap to the best direct choices was −2.56 [−3.78, −1.56]. Even matching the wider cue guard and nested views, the best direct rules obtained 177, 201 and 225. Selecting `field_strong_mixed_keep` here raised the adapted count to 175, 198 and 220. Its performance on these same pages is a selection statistic.

All paired changes use 10,000 resamples of 851 normalized titles. Direct leaders are reselected per draw where relevant. These intervals describe variation on the selection panel, conditional on using it to fit thresholds and pick settings. The files retain the separate decisions, exact pointer scores, simultaneous intervals and additional alternatives.

[Threshold results](../results/borage_val_qa_summary.csv) · [Rendered screens](../results/borage_val_screens.csv) · [All paired comparisons](../results/borage_val_comparison.csv) · [Expanded selection](TARRAGON-SELECTION.md)
