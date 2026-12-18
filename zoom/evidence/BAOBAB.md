# Can we fix the twofold reading result by choosing a better stopping point?

**No choice of when to stop made the current order reliable on the second queue.** The most favorable fixed allowance passed in 119 of 10,000 article resamples. Even an evaluator who saw all the correct answers and the competitors' prices and could then choose any stopping point passed in only **437**. The first figure is a retrospective upper bound for common budgets. The second bounds every stopping rule using these same bids, replies and order on these draws. Changing the order or the answers can change that bound.

[Study](../BAOBAB.md) · [Proof](../THEORY.md#1021-testing-every-budget-without-assuming-that-more-reading-helps) · [Historical offers](CHERRY.md) · [Live service](CASHEW.md) · [Price tests](SUNDEW.md)

## Why the original queue can look promising

Keep both 2,048-question queues, every article, the existing hard groups and the independent mix of 131,316 priced competitors. The local rule makes its compact proposal at one address. The full control uses all eight for the first priority. Both inspect up to eight sources with the expensive model in the same manner as before. The earlier archive allows us to evaluate actual replies at every possible stop. It includes responses the live service never purchased. This analysis grants no free access to them in a deployment.

On the [first queue](../results/baobab_tune_local_stops.csv), 1,310 to 1,596 purchases passed all three gates at one point of tolerance. On the [second queue](../results/baobab_check_local_stops.csv) the range narrowed to 1,473 through 1,535. There were 4,043 physically distinct stopping positions on that second queue, including zero and the last of 4,042 available calls. The best overall answer F1 was 86.002 at 2,029 calls. It fell short of the eight-read 86.146 even before checking other quality, cost or hard cases.

## What happens when the collection changes?

Each resample includes 48 whole articles with replacement. Rerun the priority process with each new multiplicity. For a common allowance between zero and 16,384, scale to the draw's actual request count, round down and charge only calls that could be made. Also allow a separate retrospective choice among **all** physically attainable stops in each draw. Recompute the best equal-work mixture for each one, and use the previously verified price for meeting four quality floors together in that same draw. Success requires quality, at most half the rival's reading cost and a strictly positive F1 difference at matched mean work.

| Queue and initial observation | Loss allowed | Passes at 1,535 | Most favorable common allowance | Passes at that allowance | Passes with any physical stop |
|---|---|---:|---:|---:|---:|
| [First, one address](../results/baobab_tune_local_summary.csv) | None | 633 | 1,521 | 649 | 1,580 |
| First, one address | 1 point | 391 | 1,377 | 704 | 1,623 |
| [First, eight addresses](../results/baobab_tune_full_summary.csv) | None | 553 | 1,517 | 583 | 1,456 |
| First, eight addresses | 1 point | 398 | 1,381 | 715 | 1,640 |
| [Second, one address](../results/baobab_check_local_summary.csv) | None | 46 | 1,579 | 57 | 160 |
| **Second, one address** | **1 point** | **86** | **1,490** | **119** | **437** |
| [Second, eight addresses](../results/baobab_check_full_summary.csv) | None | 40 | 1,599 | 49 | 163 |
| Second, eight addresses | 1 point | 80 | 1,428 | 117 | 435 |

Every row uses 10,000 draws. All hard denominators were defined. There is no guarantee of monotonicity in the allowed loss. Relaxing a floor can let a competitor qualify more cheaply. The historical one-address result is **46 strict** at 1,535 calls. The independent live execution gave **45 strict**, with both giving 86 at one point. Keep both records.

## Which obstacle should the next design attack?

Hold the second queue, local observation and one-point loss fixed. For diagnosis only, omit one condition and let the evaluator pick the best stop for that draw. No such relaxed score counts toward the goal.

| Conditions removed | Draws with at least one successful stop |
|---|---:|
| None | 437 |
| Equal-work F1 advantage | 469 |
| Source accuracy | 438 |
| Late retrieval F1 | 519 |
| Hard locator F1 | 2,774 |
| Both hard groups | 3,789 |
| Overall answer F1 | 4,671 |
| Twofold cost | 6,974 |

The failures overlap, so the numbers cannot be added. The median smallest shortfall on the four measures inside the twofold price limit was 2.86 points, with the central 95% of draws spanning 0.79 to 17.85. Among 6,974 draws where some prefix could meet the quality and positive-gain requirements regardless of cost, the median first successful prefix came **381 purchases after** the price limit. A promising intervention must protect the late-locator cases and improve what the cheap reply says, or move useful payments substantially earlier.

## Verification

The full [second-queue allowance counts](../results/baobab_check_local_budgets.npz) have separate rows for all gates and tolerances. An independent replay reconstructs joint counts using half-open ranges of successful physical stops mapped back to common allowances, including empty preimages. Every one of the earlier seven prices per route and queue was tested at both tolerances. All nine earlier pass counts per setting matched. The largest discrepancy in quality means was under $7\times10^{-16}$ and the largest discrepancy in F1 gains or their paired limits was below $2\times10^{-13}$ points. [Second queue checks](../results/baobab_check_local_history.csv) · [First queue checks](../results/baobab_tune_local_history.csv).

Recomputing the complete records twice and replaying the summaries gave identical results. This is a fixed-order bound on the observed resamples. It estimates neither the probability of success on future books nor the speed of a reader.
