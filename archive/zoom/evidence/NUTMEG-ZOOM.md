# Can we get more complete answers by respecting document structure?

[Guards](../NUTMEG.md) · [Placement](../NUTMEG-PLACE.md) · [Earlier policies](../NUTMEG-REFERENCE.md) · [All screens](../results/nutmeg_eval_zoom_summary.csv) · [Paired comparisons](../results/nutmeg_eval_zoom_paired.csv)

**Only under a changed constraint.** On 7,830 Natural Questions pages, opening cuts between blocks while protecting original negation markers and additional exclusions added 54, 47 and 24 complete literal answers compared with the same reader using the previous broad guard. But 345, 359 and 377 screens omitted a marker that the broad rule retains. The strongest direct placements allowed the same new boundaries also did better at each width. We keep the original acceptance condition.

## Why this matters

A table cell may belong to a long stretch that the sentence detector treats as one sentence. If a cue appears in that stretch the wide guard can force the entire stretch into a short view, or force it out. A break at the cell can free space, but a header or adjacent exception could change the meaning. We separately counted cutting a protected sentence, omitting a cue on the far side of the cut and omitting a cue while showing a complete short answer. A cue omission is a concrete risk. These counts do not measure semantic inversions.

Each question received the same page, proposals and choice of top answer as before. Only the guard changed for the main comparison. Each of the three nested views keeps the earlier source words and uses at most three excerpts. The outcome requires **all** components of a literal answer at their source positions. It can succeed with a wrong named answer. All 7,830 questions stay in the denominator, including the 4,490 without a literal positive.

## What was gained at each width?

| Words | Earlier wide | Conservative | Gained / lost | Change in points [paired 95%] | Best direct with same guard | Best nested direct with same guard |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 2,327 | 2,381 | 59 / 5 | +0.690 [0.496, 0.894] | 2,401 | 2,398 |
| 112 | 2,582 | 2,629 | 50 / 3 | +0.600 [0.422, 0.787] | 2,653 | 2,650 |
| 224 | 2,805 | 2,829 | 29 / 5 | +0.307 [0.166, 0.458] | 2,840 | 2,840 |

The average against the earlier wide version of the same reader was +0.532 points [0.385, 0.688]. The simultaneous lower bounds across widths were +0.459, +0.387 and +0.140. Against the 185 direct methods sharing the new rule the differences were −0.255 [−0.535, −0.077], −0.307 [−0.548, −0.167] and −0.140 [−0.306, −0.051]. Against the 129 nested direct alternatives they were −0.217, −0.268 and −0.140. Average gain against the latter was −0.209 [−0.373, −0.123]. The otherwise identical direct reader moved from 2,306, 2,561 and 2,789 to 2,357, 2,609 and 2,816. Other methods benefit too.

Correct named answers delivered by the structured reader increased from 960, 1,006 and 1,066 to 981, 1,020 and 1,074. The same-guard direct leaders reached 981, 1,021 and 1,074. Earlier direct readers satisfying the broad guard reached 1,086, 1,137 and 1,211. The changed boundary is insufficient to fix selection.

## How much of the gain depends on crossing a cue?

| Guard | Complete at 48 / 112 / 224 | Missing original cue | Missing hard cue | Missing wide cue |
|---|---:|---:|---:|---:|
| Wide | 2,327 / 2,582 / 2,805 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Top-level edges, conservative | 2,362 / 2,610 / 2,818 | 0 / 0 / 0 | 0 / 0 / 0 | 239 / 266 / 287 |
| All edges, conservative | 2,381 / 2,629 / 2,829 | 0 / 0 / 0 | 0 / 0 / 0 | 345 / 359 / 377 |
| All edges, original protection | 2,438 / 2,681 / 2,860 | 0 / 0 / 0 | 441 / 489 / 456 | 774 / 837 / 820 |
| Top-level edges | 2,513 / 2,754 / 2,895 | 762 / 873 / 903 | 1,048 / 1,200 / 1,233 | 1,258 / 1,441 / 1,498 |
| All edges | 2,596 / 2,820 / 2,933 | 1,148 / 1,239 / 1,270 | 1,536 / 1,674 / 1,690 | 1,821 / 1,982 / 2,004 |
| Original cue only | 2,493 / 2,688 / 2,860 | 0 / 0 / 0 | 635 / 692 / 659 | 1,822 / 1,861 / 1,812 |

The conservative rule split a previously protected sentence on 490, 628 and 749 questions. Among the 59, 50 and 29 newly complete answers, **41, 34 and 25** occurred with a missing wide cue. The analogous losses numbered 4, 1 and 1. Subtracting these transitions leaves a net +17, +14 and **zero** without a measured omission. Some of these still involve a partial protected sentence. Filtering each width after grading is a diagnostic only. It would also risk breaking nesting.

On 4,177 questions overlapping older MRQA work the conservative version supplied every changed literal outcome. On [the other 3,653](CARAWAY.md) it moved 263, 317 and 367 displays with no change in literal successes. Only 87 in this group have literal positives. The result cannot establish transfer.

## Audit

This exploratory comparison used 10,000 paired draws of 6,930 normalized titles, reselecting controls within each draw. We reconstructed [3,146 earlier policies](../results/nutmeg_eval_reference.csv) and rebuilt [1,316 displays](../results/nutmeg_eval_views.csv) per question before final grading. All 376 repeated conditions had to match. The 940 new conditions bring the total to 4,086, with 3,303 direct controls including the relaxed alternatives. Their broadest literal leaders reached 2,606, 2,833 and 2,937. They use looser constraints. The old wide comparison remains separate.

The first final grading process stopped on a missing import before reading any grades. The driver digest was `af2fe47f39259bddec5740863f07d620a4cc60bf55c4f7681442ed0e006a59b2`. The [corrected driver](../experiments/nutmeg_zoom.py) imports the same six measures from their defining module. We added five [entry-point tests](../tests/test_nutmeg_driver.py) and refreshed the [code digest](../NUTMEG-ZOOM-CODE.sha256) before the new run. All screens and all statistical choices were unchanged. The numeric archives allow replay without private source text.
