# Does solving the full interval field change what is visible?

[Reader comparison](BORAGE-SELECTION.md) · [Equation](../TARRAGON.md) · [Solver accuracy](TARRAGON-RESOLUTION.md) · [Displays](../TARRAGON-PLACE.md) · [Comparisons](../TARRAGON-GRADE.md)

**A better endpoint supply matters more here than a more accurate solve.** On 887 Natural Questions pages, changing the reader while holding the primary planning algorithm fixed improved mean complete-answer coverage by 2.63 points [1.58, 3.78]. Iterating from the first update to the converged field changed it by +0.15 [−0.19, 0.53]. These pages set thresholds and select policies. All comparisons here are exploratory.

## How we chose a single rule

Each reader supplies 136 early displays, 180 additional plans and 204 new placements over the interval distribution. The new primary uses the trained reader, the full endpoint distribution, a unit reward per complete interval, 128 retained protected intervals and joint planning. Within each reader we separately selected one nested wide-guard solved rule for its mean coverage here. The original reader selected a containment reward and joint planning. The trained reader selected the warmer unit reward and placed the largest screen first. Neither uses the other reader to make a decision.

| Complete answers among all 887 | 48 words | 112 words | 224 words | Mean coverage |
|---|---:|---:|---:|---:|
| Fixed solved rule | 180 | 206 | 236 | 23.37% |
| Same settings, just one sweep | 178 | 205 | 235 | 23.22% |
| Selected trained rule | 182 | 210 | 240 | 23.75% |
| Best direct by width, also nested and wide | 185 | 211 | 241 | 23.94% |
| Best direct by width, up to three excerpts | 194 | 217 | 244 | 24.61% |

The primary lost 1.24 points [−2.44, −0.64] on average to the full direct comparison and 0.56 [−1.21, −0.38] to direct choices with identical nesting and guard restrictions. Even the selected rule lost 0.86 [−2.07, −0.30] and 0.19 [−0.72, −0.11] respectively. Resampling reselects the competitor from both readers on each of 10,000 paired normalized-title draws. The method chosen on this panel remains fixed. Interpret all intervals as descriptive here.

## What increasing resolution did

Retaining 128 protected intervals instead of 24 at the fixed equilibrium changed coverage by −0.08 points [−0.45, 0.27]. Using 128 instead of 384 changed it by +0.08 [0.00, 0.19]. Keeping more of this posterior did not by itself rescue the display. This intervention changes how much of a solved distribution enters planning. The separate [solver study](TARRAGON-RESOLUTION.md) changes numerical accuracy before that step. The three word allowances change what the reader may actually see.

[Selected rule identifiers](../results/tarragon_val_selected.csv) · [Screens and literal support](../results/tarragon_val_screens.csv) · [Comparisons and simultaneous intervals](../results/tarragon_val_paired.csv) · [Freeze for transfer](../GINGER-LOCK.md)
