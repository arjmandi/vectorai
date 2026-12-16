# Can an easy question lend some of its search to a hard one?

**Yes. On 19 novels a shared budget of 247 candidate passages per question matched four evidence measures from the old search at 512. The best common fixed mixture needed 265.91.** Another adaptive method that used only the predicted number of required passages to allocate space got there at 240. This is a result about the length of the list a reviewer would receive. It does not show twofold inference savings, a special advantage for the differential equation, or reliable preservation of every subgroup.

[Question](../EXTENT.md) · [Choices](../EXTENT-FIT.md) · [Derivation](../THEORY.md#538-learn-the-arrival-of-the-last-required-passage) · [Every width](../results/extent_curves.csv) · [Crossings](../results/extent_levels.csv) · [Reproduction](../REPRODUCE.md#eu-sharing-a-list-of-candidate-passages)

## What moves when the user changes the budget?

A group of 32 questions about a single book has 8,192 slots at a mean of 256. Someone must choose which question receives the next slot. We predict how far down each result list the **last required passage** will appear. A model trained on 700 gradeable development questions uses the shape of the scores, clues in each question, and forecasts of which locations are likely partners. A diffusion equation smooths the estimated benefit over adjacent ranks. The reader reserves the first eight for everyone. It then buys the most valuable groups of slots, including an apparently weak slot if it opens access to a promising one. The candidate order is fixed to [Incoming](RECIPROCAL.md). Every larger budget preserves all earlier locations.

For each of 68 groups of up to 32 arrivals we verified **all 505 budgets** from 8 through 512. The total always equaled the promised number of places. Each request stayed in its own group and edition. The entire [ledger](../results/extent_bills.csv) includes 1,953 requests. The percentages below weight the 19 eligible works equally. Counts pool 1,861 gradeable requests across them.

| Reader and mean width | Complete | Coverage | Four complete | Four coverage | Four cases complete | One-source complete |
|---|---:|---:|---:|---:|---:|---:|
| Previous, 512 | 79.34% | 91.98% | 55.45% | 84.95% | 269 / 480 | 450 / 459 |
| Incoming, 256 | 78.35% | 91.66% | 55.01% | 85.39% | 263 / 480 | 449 / 459 |
| Shared, 128 | 68.91% | 86.49% | 41.32% | 77.97% | 197 / 480 | 437 / 459 |
| **Shared, 247** | **80.58%** | **91.99%** | **62.20%** | **87.38%** | **300 / 480** | **441 / 459** |
| Shared, 256 | 81.09% | 92.21% | 63.31% | 87.78% | 305 / 480 | 441 / 459 |
| Predicted count, 240 | 80.22% | 91.99% | 62.07% | 87.42% | 298 / 480 | 444 / 459 |

**Who pays?** With an average allowance of 256, one-source questions got 110.3 places and four-source questions got 327.8. Relative to Incoming at the same budget, four-source successes rose by 42 but one-source successes fell by eight. The changes cover [individual budgets of 8 to 512](../results/extent_costs.csv). With one question at a time the adaptive result reduced exactly to fixed Incoming, which needed 271 places. With groups of 8 and 128 the first crossing was 239 and 250 respectively. These results matter for a joint reading list, not for individual customers expecting a guaranteed 256 passages each.

**What about a genuinely short list?** At 32 places, shared allocation lifted four-source completions from 44 to 49. The count method got 53. Paid, the previous reader with 64 neural reviews, still had more overall successes at that width, 931 versus 895 for the shared field. No choice here reached all four targets at 128.

## How much of the possible improvement did we get?

We let a fixed alternative choose any of the nine [earlier rankings](BREADTH.md) and any length from 8 to 512. It could mix them at random in the proportions most favorable on these test results. A single mixture had to reach **all four** targets. An [independent price check](../results/extent_limits.csv) bounds the optimum to within 0.001 places for each row below.

| What the planner knows when choosing the width | Match all four | Allow one percentage point less on each |
|---|---:|---:|
| One fixed mixture for all books | 265.91 | 251.13 |
| Choose the best mixture for each book after grading it | 218.84 | 203.83 |
| Know the right addresses for each question in the Incoming order | 51.68 | 46.52 |
| Adaptive field with the actual group limit | 247 | 219 |

The first [optimal mixture](../results/extent_mixtures.csv) uses 241 addresses on 44.64% of requests and 286 on the rest, all from Incoming. The saving of 247 against that mixture is **7.1%**. The second row can transfer resources across books using their grades. The third knows the answer locations and can spend even the unused space from another queue. Those lower costs show how far the forecasts could still improve. They are unavailable in service.

## What did the equation contribute?

The [development search](../results/extent_grid.csv) chose smoothing radius 0.1. On the [four validation folds](../results/extent_folds.csv), the conditional distributions reproduced the corresponding tree predictions within $4\times10^{-15}$. At test, a separate calculation found that even the largest gap from a fractional allocation was below 0.077 units of predicted benefit **for a whole group**, inside the [theoretical bound](../results/extent_proof.csv). That is a check on the scheduling calculation. The forecasts could still be wrong.

Without diffusion the crossing was 245. The count-only procedure needed 240 and an independent-draw approximation 243. At 256 the unsmoothed and even the simple next-slot schedule scored slightly higher than the main field on balanced utility. For that measure we average complete plus half coverage over the full and four-source groups. The main field improved on fixed Incoming by 0.0625 units, with an individual work-bootstrap interval of [0.0422, 0.0841]. Its interval against the count control was [−0.0162, 0.0138]. The [42-comparison band](../results/extent_effects.csv) has radius 0.0802 and includes zero even against fixed Incoming at 256. The main crossing at 247 rests on a margin of only **0.015 percentage points** in overall coverage, measured after seeing the curve. This is an exploratory observation on reused books.

The new scoring stage still depends on whole-book link forecasts. We measured which paragraphs a later reader *could* see, without invoking that later reader or assuming that each extra candidate costs the same number of tokens. The next obstacle is improving the short list without making the easiest answers less reliable.
