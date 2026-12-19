# Does the equilibrium improve the proposed answer?

**Most of the small measured difference came from where the reader spent checks.** Against one update the equilibrium gained 0.231 F1 points. Exchanging the schedule accounted for +0.237. Exchanging the compact answer accounted for −0.005. Both intervals include zero. The much larger gain over indiscriminate allocation survived replacing the equilibrium itself.

[Live experiment](SWITCH.md) · [Exchange plan](../SWITCH-PATHS.md) · [Proof and assumptions](../THEORY.md#1066-can-we-distinguish-the-proposed-answer-from-the-decision-to-check-it) · [All scores](../results/switch_paths_scores.csv) · [Paired effects](../results/switch_paths_effects.csv)

## Nine ways to answer the same question

For each of 2,048 questions, combine the full calls bought under one schedule with the compact answer from another model. Keep the candidate address, full reader and literal quotation checks. Exchange the suggested interval, validity and overlap features together. Each schedule costs 1,535 full checks in total. Diagonal cells reproduce the actual services. The other cells are offline comparisons using observations bought and sealed earlier.

| Where to spend checks ↓ / whose suggestion to use → | Equilibrium | One update | Independent gains |
|---|---:|---:|---:|
| Equilibrium | **85.386** | 85.383 | 85.368 |
| One update | 85.141 | **85.155** | 85.130 |
| Independent gains | 85.117 | 85.131 | **85.114** |

Start with one update on both decisions. Changing only allocation improves F1 by 0.229 points. Changing only the proposal first costs 0.014 points. The resulting second changes contribute +0.003 and +0.245 respectively. Average both orders to split the difference. Their interaction is +0.016 [−0.128, +0.067]. All calculations use unrounded scores.

| Equilibrium minus alternative | Allocation, 95% limits | Proposal, 95% limits | Total, 95% limits |
|---|---:|---:|---:|
| One update | +0.237 [−0.093, +0.559] | −0.005 [−0.075, +0.029] | +0.231 [−0.107, +0.547] |
| Independent gains | +0.262 [−0.112, +0.507] | +0.010 [−0.030, +0.044] | +0.272 [−0.113, +0.517] |

The primary comparison uses 10,000 paired article draws on the same 48 articles. The simultaneous limits for allocation and proposal versus one update are [−0.135, +0.618] and [−0.094, +0.036]. Recomputing work on each draw changes the number of calls per question while holding the budget per request constant up to rounding. These exploratory limits describe uncertainty across the observed articles. Small intervals on these two comparisons do not give a general equivalence guarantee.

## Could changing the numerical batch explain this?

A changed schedule can put a question into a different batch. The live comparison changed one shared full-reader boundary against independent gains. We therefore also fixed a single observed full trajectory for each request before crossing bids with proposals. Take the longest already measured trajectory, including the additional checks made for the original audit. Resolve ties first in service order and then in reverse. This selection uses no labels. Change the initial bid, keep all subsequent raw observations and recompute every allocation.

Both common records contained **2,169** measured calls. We inserted the first unobserved bid for each unfinished row and followed all calls with an independent priority queue. [All 18 allocations](../results/switch_paths_coverage.csv), including shuffled bids and both common traces, covered the original queue and the 10,000 draws. No unmeasured call was needed. Each allocation covered 15,328,214 assignments counting replicated requests.

Neither shared record changed the observed allocation addresses or the aggregate scores. Some resamples did change. For instance, reversing the tie order changed an outcome on 116 draws with equilibrium bids, with a maximum change of 0.168 points rounded upward across the four measures and three proposals. The unrounded aggregate data are in the [numerical replay](../results/switch_paths_draws.npz). This checks sensitivity to two observed ways of fixing the full reader. It cannot characterize all future batches.

The [original shuffled tests](../results/switch_paired.csv) give +3.99, +3.61 and +3.55 F1 for directing checks instead of shuffling the bids. Each interval excludes zero. The practical result concerns deciding when to read, with a familiar source collection and a fixed count of checks. This replay creates no fresh service clock.
