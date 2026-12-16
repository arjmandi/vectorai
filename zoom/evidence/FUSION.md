# Can we tell when the right passage is still missing?

**After two reads, the main estimate predicted that the winning passage would still be unread 9.60% of the time. The observed frequency was 9.43%.** Using the previous clock model gave 8.90%. The closer forecast cost an additional 0.054 reads per question. Its advantage of 0.033 F1 point is too small to resolve on these data.

[Question and plan](../FUSION.md) · [What the probabilities mean](../THEORY.md#665-what-one-local-probability-identifies-about-the-next-purchase) · [How to rerun](../REPRODUCE.md#gx-combine-evidence-after-each-purchase) · [Previous continuous solution](CHIME.md) · [Prefix forecasts](../results/fusion_calibration.csv)

## How the reader chooses

We kept the eight candidate passages and the earlier order by predicted benefit. The first paid observation is compulsory in the primary trial. After a response the model estimates the probability that this passage wins, considering only that reply and the cheap information already available for all eight. One version accumulates the evidence from every observed reply. The earlier version imagines a competition and keeps the smallest estimated finishing time. Each keeps only one running number for the update. They must agree on the first two purchase decisions. The new reader stops when the predicted benefit of the **next** purchase no longer covers its price. This need not maximize the total expected reward.

For each of three familiar collections of 10,000 questions, we committed the purchase orders for 144 readers before generating any diagnostic forecasts or calculating scores. We checked each recorded order, passage count and wrapped token charge. The sixteen clock controls reproduced the prior order and set hashes on every collection and all 64 score rows including pooled totals. The measurements below are from replay, with no neural serving time comparison.

## Two different targets

For the first target, a winner is the location the full eight-passage reader will prefer. For the second, it is the source assigned by the dataset. On **945** of the 30,000 questions, no candidate contained the assigned source. We counted no remaining positive event for any prefix on those cases. A model that distributes all its initial source probability among the eight alternatives misses this possibility.

| Rule | Winner Brier error | Source Brier error | Winner missed at ≤1% | Source missed at ≤1% |
|---|---:|---:|---:|---:|
| Unchanged prior mass | 0.03327 | 0.03574 | 247 / 138,639 | 397 / 144,008 |
| **Add evidence** | **0.02529** | **0.03661** | **96 / 155,624** | **229 / 141,650** |
| Earliest clock | 0.02533 | 0.03460 | 109 / 156,772 | 231 / 142,852 |
| Average both | 0.02493 | 0.03526 | 93 / 155,793 | 229 / 141,981 |
| Product lower bound | 0.02938 | 0.03430 | 1,693 / 181,528 | 1,570 / 174,860 |
| Use the last reply alone | 0.79542 | 0.80210 | 8 / 19,220 | 45 / 16,604 |

Each entry covers all seven nonterminal prefixes of every question, including prefixes a service would never buy. Brier error is the average squared difference between a probability and a zero-or-one outcome. The last two columns count surprises among forecasts of at most 1% chance that a relevant passage remains. A low average error can conceal costly mistakes. The product formula is a lower bound under [particular observation assumptions](../THEORY.md#666-bounds-when-the-race-time-is-only-partially-observed). It is especially risky to use it as if it were the true probability.

## What did the purchases recover?

| Decision | Mean reads | Answer F1 | Change on late sources | Change on hard sources |
|---|---:|---:|---:|---:|
| Full reader | 8 | 85.483 | 0 | 0 |
| Winner, summed, two states | 2.095 | 85.367 | +0.277 | −0.386 |
| Winner, summed, fifteen states | 2.097 | 85.465 | +1.262 | −0.139 |
| **Winner, summed, direct** | **1.961** | **85.522** | **+2.174** | **−0.360** |
| Winner, clock, direct | 1.907 | 85.489 | +1.978 | −0.054 |
| Source, summed, direct | 2.162 | 85.605 | +2.557 | +0.424 |
| Source, clock, direct | 2.118 | 85.589 | +2.454 | +0.664 |
| Winner, separate prices chosen on design data | 1.462 | 84.562 | +3.437 | −0.287 |
| Same family targeted at one read | 0.995 | 84.372 | −13.922 | −31.365 |

The first six reduced readers use a compulsory first purchase with the previous fixed prices. The last two use summed evidence and an optional first purchase. Changes are in F1 points against the full reader. The late and hard sets are the 1,244 and 480 questions with the true source in positions four to eight according to retrieval or the locator, respectively. Their memberships can overlap.

**Primary result.** The summed estimate stopped after one observation 23,353 times and bought all eight on 2,014 questions. The mean was 1.961 [1.871, 2.055] with 346.78 wrapped tokens per request. It scored 91.233% correct source. All four point estimates passed the one-point quality limits on all three collections. In 10,000 paired article resamples the one-sided 1% lower endpoint for hard F1 was −1.740 points. The permitted loss was one. The one-read target also failed. The primary reader beat the best fixed-count lottery for average F1 by 0.839 [0.652, 1.042] point at the same allowance.

The primary reader bought different sets from the clock reader in 1,472 cases, stopping earlier in 449 and later in 1,023. None differed before a third purchase was considered. The paired change in reads was +0.054 [0.045, 0.065]. The paired change in F1 was +0.033 [−0.006, +0.075] point. The bracketed intervals are descriptive central 95% article resamples.

**Separate prices.** We compared 359,948 designs on 3,072 prior questions and selected 72 under the previous six rules. The 1.462-read variant met the four pooled averages but lost 2.507 points on its weakest measure in the first collection. At the same prices the unrestricted clock search cost 1.371 reads with a loss of 3.867 hard points. A more conservative source variant passed the pooled uncertainty screen at 1.815 reads but lost 1.920 points on one measure in the first collection. The [earlier simple source rule](CHIME.md#how-much-work-remains) still passes both screens at 1.698. The many comparisons and reuse of the questions make this a candidate for another test.

[Design search](../results/fusion_search.csv.gz) · [Selected settings](../results/fusion_selection.csv) · [Frozen choices](../output/fusion-settings.json) · [Receipts](../results/fusion_actions.csv) · [Order changes](../results/fusion_contrasts.csv) · [Scores](../results/fusion_summary.csv) · [Article totals](../results/fusion_articles.csv.gz) · [Intervals](../results/fusion_intervals.csv) · [Paired differences](../results/fusion_paired.csv) · [Equal-work mixtures](../results/fusion_envelope.csv) · [Decision](../results/fusion_decision.csv)
