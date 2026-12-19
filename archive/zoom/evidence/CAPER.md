# Does protecting hard questions change which competitor wins?

[Plan](../CAPER.md) · [Measured services](MACADAMIA-TIME.md) · [24 comparisons](../results/caper_races.csv) · [Winner counts](../results/caper_winners.csv)

**Yes.** On the same 2,048 questions, one fixed read per question qualified at 85.50 F1 and 91.75% correct sources. It averaged **15.17 seconds**. The adaptive reader spent **16.37 seconds** on 1,535 full reads and all other work. It scored 85.39 F1 and 92.24% correct sources. Allowing one point on each of these measures, the cheaper fixed service wins. Under strict parity the primary fails, even though its time is lower than the cheapest qualifying alternative.

That fixed competitor scored 50.19 F1 on late search and 21.83 on late location. Adaptive reading reached 62.60 and 51.32. Now require these two smaller groups to stay within one point too. The fastest fixed alternative costs 20.72 seconds. An earlier voting service costs 16.68. A different adaptive allowance costs 16.24. Keep all three comparisons.

## Repeating the quality comparison 10,000 times

Each draw resamples articles in pairs, keeping all delivered answers for all readers. Use the higher archived or observed eight-reader benchmark separately in each metric and repetition. Keep the two clock readings for each method fixed. Recompute who qualifies and select the fastest qualifying rival afresh. The service must qualify and win on the **same** draw for a speed claim.

| Quality limits | Rivals | Primary passed | Passed and faster | Passed and ≥2× faster |
|---|---|---:|---:|---:|
| Two strict | All 30 | 683 | 133 | 0 |
| Two within one point | All 30 | 6,889 | 248 | 0 |
| Two within one point | 27 outside the new family | 6,889 | 861 | 0 |
| Two within one point | 20 fixed | 6,889 | 861 | 0 |
| Four strict | All 30 | 355 | 114 | 0 |
| Four within one point | All 30 | 3,530 | 336 | 0 |
| Four within one point | 27 outside the new family | 3,530 | 3,247 | 1 |
| Four within one point | 20 fixed | 3,530 | 3,247 | 83 |

All rows have denominator **10,000**, including draws where the adaptive reader missed a quality limit. Every draw had a defined comparison. The strict rows also have zero twofold wins when all 30 rivals can compete. The cheapest qualifying service in a draw can be slower than the cheapest service in the original sample.

For the two one-point limits and all 30 alternatives, adaptive minus reselected rival was −0.12 answer points [−1.10, +0.47] and +0.49 source points [−1.32, +1.05]. The price ratio was 0.927×, with a central range of 0.927× to 1.266×. For the four one-point limits the differences were +0.10 [−1.35, +0.55] and 0.00 [−1.50, +0.73]. The price ratio was 0.9925× [0.956×, 1.407×]. These ranges describe uncertainty from article composition and eligibility. They cannot establish variation of the clock or replanning performance on another queue.

## Which obstacle has to move?

The 15.1671-second comparison permits 7.5836 seconds overall. The primary's index already consumes 6.8984, leaving **0.6852 seconds** of the 9.4667 actually spent after indexing. Even its initial search costs 2.747 seconds. Keeping the rest of the system unchanged, no way of skipping full reads alone could suffice. A free post-index service would fit this price, so setup alone is not an impossibility proof. This diagnostic uses an unusually small number of requests per source paragraph. For the original 10,000-request queue per collection see the [separate bound](RUE.md).
