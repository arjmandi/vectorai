# How much can a finer field recover?

**Near the finest grid, placement resolution accounts for very little of the missing evidence.** With a 16-word step, sampling every possible starting word instead would enable a correct 48-word quotation for at most 21 additional questions out of 7,830. With a much coarser 64-word step, that gain rises to 636. This identifies where better spatial resolution has room to matter.

[Unmarked measurement](../KAPOK-RESPONSE.md) · [Follow-up using the references](../KAPOK-GRID.md) · [Screen field and gradient](../THEORY.md#1015-learning-a-distribution-from-every-possible-screen) · [Counting argument](../THEORY.md#1016-the-exact-effect-of-changing-the-placement-resolution) · [All measured grids](../results/kapok_grid.csv)

## An experiment on the same words at eleven resolutions

Keep all six readers and all 1,308,267 distinct address proposals fixed. At step 16 a screen may start at positions …, −16, 0, 16, 32, …. Clip to the article and round inward to the nearest legal cuts to avoid splitting a source token or a sentence with a protected cue. Count a question once if **any** correct proposal fits completely. A placement at step 1 is the finest possible on the stored word positions. The grading program knows which proposals are correct. A deployed reader still has to predict one.

| Step in words | 48 words | 112 words | 224 words |
|---:|---:|---:|---:|
| 1,024 | 168 | 699 | 1,422 |
| 512 | 242 | 823 | 1,643 |
| 256 | 418 | 1,213 | 2,221 |
| 128 | 822 | 1,996 | 2,437 |
| 64 | 1,606 | 2,317 | 2,457 |
| 32 | 2,177 | 2,332 | 2,468 |
| 16 | 2,221 | 2,337 | 2,470 |
| 8 | 2,234 | 2,341 | 2,471 |
| 4 | 2,240 | 2,343 | 2,472 |
| 2 | 2,240 | 2,346 | 2,473 |
| 1 | 2,242 | 2,346 | 2,473 |
| Up to three excerpts at unit resolution | 2,245 | 2,346 | 2,473 |

The change from step 16 to 1 is +0.27 percentage points [0.15, 0.40], +0.11 [0.05, 0.19] and +0.04 [0.00, 0.09]. The corresponding three-width simultaneous limits are [0.14, 0.43], [0.04, 0.22] and [0.00, 0.10]. The last lower limit is zero. Each estimate uses all questions and 10,000 paired normalized-title draws. The step-16 losses include just one, zero and zero questions requiring lists. At 48 words 20 of the 21 additional questions are in the earlier overlap group. The [fitting and selection panels](../results/kapok_grid.csv) lose three and two respectively on that width.

A fixed origin can align with article structure. Averaging over all 16 possible offsets gives expected losses of 23.69, 13.44 and 5.38. The zero-origin counts at step 1,024 are especially sensitive. With a random phase the expected counts are only 114.00, 281.94 and 578.80. We computed the union of legal offsets exactly and checked each page against explicit enumeration. Every proposed answer on one page sees the same offset.

## Why the number of visible proposals gave a different impression

Before grading, [the full candidate inventory](../results/kapok_resolution.csv) had 868,636 proposals that could fit in one 48-word interval. Step 16 missed 57,298, or 6.60%. At 112 and 224 the losses were 16,473 of 1,103,455 and 3,365 of 1,231,177. The large first count includes 49,344 list proposals. Most candidate locations are incorrect, and different locations can satisfy a question. Moving from one interval to three creates room for 160,685 more proposals at 48 words but only three more questions with any correct alternative.

The fine-grid calculation covers **28,791,146, 93,456,456 and 225,955,244 proposal–placement pairs** at the three widths. These are counts of overlapping events, not independently drawn pictures or additional reader passes. The probability calculation needs only two changes per nonempty interval. Its [native implementation](../native/kapok.cpp) was checked against dense placement matrices, finite differences of the loss, and screens with a gap close to 100 million positions. This field measures disclosure of source words. No result here implies increased semantic precision, a new information source or a twofold service speedup.

[Prior proposal limits](KAPOK-BANK.md) · [Resolution runner](../experiments/kapok_resolution.py) · [Grading runner](../experiments/kapok_grid.py) · [Anonymous title counts](../results/kapok_eval_grid.npz)
