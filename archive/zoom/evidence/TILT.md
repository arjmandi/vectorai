# Can we buy less without abandoning the hard cases?

**A secondary reader needed 1.452 full checks on average across the original 30,000 questions. It met the four quality criteria by a narrow margin.** The previous strongest reader used 1.698. The main new reader used 1.770 and missed the uncertainty threshold. None of the selected readers reached one paid check with the required quality. The expanded comparison also found a much cheaper fixed alternative for adversarial questions.

[Design](../TILT.md) · [Diagnostic amendment](../TILT-DIAGNOSTIC.md) · [Equations](../THEORY.md#677-three-different-costs-of-declining-every-observation) · [Reproduce](../REPRODUCE.md#hf-separate-three-decisions-about-quotations) · [Earlier reader](VERDICT.md)

## Three decisions

Before reading a passage the controller estimates how much the best of eight observations could add to the first proposal. This uses the predicted likelihoods of possible replies. The service can return its original quotation immediately. After paying for a reply, the controller updates the chance that the correct source is still among the uninspected locations. Finally it ranks **only the paid answers** with a separate bonus that can favor sources that started low in the ranking.

A single design calculation gives all the scores over the three choices. Each step belongs to a rectangle of opening and continuation prices. The chosen answer can change at most three times as we increase the terminal bonus from zero to any positive level. The [sum of increments](../THEORY.md#678-a-monotone-final-bonus-and-a-three-dimensional-price-calculation) uses integer grades. We tallied 8,013,312 entries including repeated controls across 3,072 design questions. Of these, 984,163 passed the four average quality limits and 4,494,906 averaged at most one read. **Their intersection was empty.** This result alone covers the listed grid.

All 180 selected settings reproduced their design scores through separate sequential calls. On each of five evaluation panels we committed 281 answer and receipt records. Of these, 120 were newly executed, 55 came from frozen comparison records and the remainder repeated an identical setting. No question was charged less because another policy had already made the same purchase. Timing entries of zero for aliases and earlier controls indicate that no new timing was taken.

[Counts](../results/tilt_sweep.csv) · [Best per parameter group](../results/tilt_partials.csv) · [180 selections](../results/tilt_selection.csv) · [Service inventories](../results/tilt_service.csv) · [Actions](../results/tilt_actions.csv)

## The first attempt and the more promising result

The primary setting inherited the source ordering with premiums of two for a low retrieval rank and 32 for a low locator rank. On the design data we charged one quarter of all absolute changes against the corresponding mean gain to limit reliance on compensating errors. The choice was **zero terminal bonus**. It passed the four point estimates on the original three collections together. The 1% lower endpoint for hard F1 was −1.097 points against a floor of −1.

One secondary choice allowed the premiums to vary and used only the ordinary four design limits. It selected two and eight, with an opening price of 0.0625, continuation price of approximately 0.149 and a terminal bonus of 1.75 times the log weight. It used the same expensive information as the other readers, with no identity or annotation exposed to the policy. We highlight it because of the comparison below. Its performance needs independent replication.

| Original questions | Mean reads | Wrapped tokens | F1 change | Correct source change | Late F1 change | Hard F1 change |
|---|---:|---:|---:|---:|---:|---:|
| Previous source clock | 1.698 | 299.1 | −0.169 | −0.100 | +1.204 | +1.191 |
| **Primary** | **1.770** | **313.1** | **−0.331** | **+0.200** | **+1.808** | **+0.471** |
| Primary plus a 0.5 bonus multiplier | 1.770 | 313.1 | −0.635 | −0.227 | +1.643 | +4.782 |
| Primary order, ordinary limits | 1.505 | 266.1 | −0.902 | −0.097 | +1.124 | +1.191 |
| **Secondary, ordinary limits** | **1.452** | **255.4** | **−0.750** | **−0.367** | **+2.372** | **+2.973** |
| Secondary family, maximize F1 under one | 0.997 | 173.3 | −0.695 | −0.420 | −11.416 | −38.238 |
| Primary family, protect worst change under one | 0.997 | 177.0 | −5.815 | −3.207 | −2.870 | +5.920 |

Changes are percentage points from the same exhaustive reader at 85.48 F1 and 91.18% source accuracy. Late and hard restrict scoring to the 1,244 and 480 cases where the true source first ranked fourth or below in retrieval and in the locator, respectively. Their memberships can overlap. The original panels also appeared in earlier studies.

The secondary choice spent zero reads on 4,650 questions, exactly one on 19,698 and all eight on 824. It passed all four means individually on each 10,000-question panel. Its pooled lower endpoints in the four table columns were −0.993, −0.633, +0.357 and −0.215 points. Its upper 99% endpoint for work was 1.548 reads. The **0.007-point clearance** on mean F1 is smaller than the uncertainty we would expect to face on a new collection. A closely related choice that ignored premiums only for the opening estimate needed 1.479 reads, with the same hard F1 and a lower endpoint of −0.834 for mean F1.

## Where did the gains come from?

Of the 4,326 primary decisions to skip verification, only three involved a late passage and none involved a hard one. Forcing the initial purchase changed these outcomes for the better in 206 cases and for the worse in 30, a net gain of 0.418 F1 point. It also raised work from 1.770 to 1.915 reads. The threshold could save work on easy questions, but the cost of each omission still mattered.

The three bonus checks were added when the primary design selected zero. Holding purchases strictly identical, the 0.5 multiplier changed the selected source on 348 questions. It improved 56 and hurt 174 answers overall. On the hard questions, 36 changed, 26 improved and two declined. This is a concrete benefit for that group at the expense of the overall score. Increasing the multiplier to two raised the gain on the hard set to 12.23 points over zero bonus, while losing 2.34 points overall and 5.10 on late questions.

[Changes at identical purchases](../results/tilt_changes.csv) · [All results](../results/tilt_summary.csv) · [Counts](../results/tilt_counts.csv) · [Decisions](../results/tilt_decision.csv) · [Intervals](../results/tilt_intervals.csv) · [Primary minus alternatives](../results/tilt_paired.csv)

## A stronger fixed competitor changes the conclusion

The [earlier controls](VERDICT.md) offered 54 choices. We added the primary ordering with a constant number of checks and the three previous orders with the selected terminal score. The latter three duplicate the old direct choices because the primary bonus was zero. There are 90 entries before removing duplicates. The new priority order uses the cheap estimates and promotes low ranks just as the adaptive controller does. It never uses an observed paid result to choose an address or count.

| Collection | Minimum fixed work at four quality limits | Secondary reads | Ratio of fixed to secondary work | F1 gain at equal work, points | Stronger quality |
|---|---:|---:|---:|---:|---|
| Original three, 30,000 | 5.037 | 1.452 | 3.47× | +1.161 [0.937, 1.384] | Passed |
| SQuAD development, 10,570 | 3.588 | 1.643 | 2.18× | +0.274 [−0.182, 0.673] | Passed |
| AdversarialQA, 3,000 | 1.374 | 4.061 | 0.34× | −1.262 [−2.007, −0.661] | Failed |

Two comparisons answer different questions. The first is the exact minimum cost of a question-independent lottery that respects four **sample mean** limits. The second asks how much F1 any lottery can reach at the adaptive method's own average cost. The competitor is optimized again in every paired article resample. The first does not itself protect against sampling variation. At the second, SQuAD development still admits no gain. The displayed intervals are descriptive central 95% resamples. There is no correction across the many subsequent choices.

On adversarial questions, the cheap fixed mixture chooses a single locator reply 21.62% of the time, the priority order at depth one 59.69% and that order at depth three 18.69%. The ordering alone brings the previous **4.229** fixed minimum down to **1.374**. The primary reader passed the uncertainty checks here, took 4.651 checks and lost 0.645 F1 point [0.083, 1.431] to a fixed mixture at equal work. These are replayed purchases. A speed comparison must include actual inference, the compilation of the index and all scheduling overhead.

[Proofs](../output/tilt-fixed.json) · [Work limits](../results/tilt_limits.csv) · [Active shares](../results/tilt_shares.csv) · [Original equal-work results](../results/tilt_envelope.csv) · [Larger fixed menus](../results/tilt_expanded.csv) · [Paired article sums](../results/tilt_articles.csv.gz)
