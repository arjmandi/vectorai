# Can another stopping point rescue the same adaptive queue?

**Even perfect choice of where to stop cannot rescue 5,989 of 10,000 paired article draws at the one-point allowance.** That bound lets the evaluator choose the stopping point with the answer key, choose among nine combinations of proposals and schedules, and credit unknown later checks optimistically. The bound assumes that the same measurements, priorities and final decision rule are retained. The next question is which requests to check or what additional evidence to buy.

[Plan](../SWITCH-LIMIT.md) · [Proof](../THEORY.md#1067-can-a-different-stopping-point-rescue-the-same-adaptive-queue) · [Original queue](SWITCH.md) · [Exchanges](SWITCH-PATHS.md) · [All budgets](../results/switch_limit_curves.csv) · [Joint limits](../results/switch_limit_limits.csv)

## Was the original allowance unlucky?

Take the recorded checks in the order the queue would buy them, with the original tie rules. Stop after zero, one, two, or any number up to the original 1,535. Recover every answer from the available prefix, retaining compact fallback. Repeat on each resample of the same 48 articles with proportional budgets rounded down. Each stopping point must beat the best fixed depth or query-independent mixture at its mean work, pass all four quality limits against eight reads and cost at most half the cheapest qualifying fixed mixture. Reuse the [prices of 131,316 fixed choices and their mixtures](SUNDEW.md) within each draw.

On the observed queue there are **63** successful budgets for the equilibrium reader, every integer from 1,473 through 1,535 inclusive. The next check already costs too much. A single update passes from 1,516 through 1,535. Independent gains pass from 1,527 through 1,533 and then lose the clearance. More reading can hurt. No earlier prefix of any of the nine pairings passes strict quality and both other requirements on this queue. The strict comparison can still afford unmeasured checks.

| One-point joint successes in 10,000 draws | Equilibrium | One update | Independent gains |
|---|---:|---:|---:|
| Original 1,535 allowance | 86 | 45 | 38 |
| Best common allowance through 1,535 | 119 | 71 | 90 |
| Choose any measured stopping point separately per draw | 398 | 258 | 311 |
| Optimistic ceiling allowing all larger budgets too | 3,888 | 3,772 | 3,820 |

[Every pairing and observed interval](../results/switch_limit_scores.csv). The best common equilibrium allowance was 1,488. It was chosen after seeing all the results. At the observed cap of 1,535 only 86 draws passed. The gap between 119 and 398 is the benefit of letting an evaluator choose the stopping point separately for each draw. These are exploratory stability checks on the measured queue. They give no estimate of success on new articles.

## Why the ceiling covers unmeasured calls

Exactly 15,328,214 assignments per schedule were checked earlier against an independent priority queue. We accumulated all corresponding prefixes, recomputed them with two block sizes and compared each original endpoint with the previous replay. The per-call score changes follow the same full observations, which can differ if physically rerun in another batch.

For each draw, take half the price of the cheapest qualifying fixed mixture in total calls. Round down. That is the most the adaptive policy can spend. For any spending beyond the measured prefix, correcting a deficit of three units of total answer credit requires at least three more full calls. One call can affect at most one answer. Require the largest of the four such lower bounds, or at least one check. Treat **every** future case that passes this necessary condition as a potential success. Give the candidate a small numerical advantage at every threshold. Count the union of possible successes across budgets and across pairings, once per draw.

| Within-draw choice | Any measured prefix, strict | All budgets, strict ceiling | Any measured prefix, one point | All budgets, one-point ceiling |
|---|---:|---:|---:|---:|
| Any of the three delivered combinations | 67 | 7,519 | 477 | 3,965 |
| Any of the nine crossed combinations | 76 | 7,525 | 523 | 4,011 |

The strict ceiling is higher because requiring more from the competitor can raise its price. It is an upper bound derived from unmeasured opportunities. It does not show strict performance exceeding one-point performance. Even dropping the per-call repair limit entirely raises the one-point ceiling only to 4,042.

## Which requirements collide?

The original equilibrium path has at least one qualifying recorded prefix on 398 draws. [Leaving out one condition at a time](../results/switch_limit_omissions.csv), while keeping the benchmark price fixed, admits another 4,263 if the overall F1 floor is ignored, 2,928 if the price requirement is ignored and 1,749 if late-locator protection is ignored. Removing late-retrieval protection adds 70. Removing the source floor alone or positive equal-work gain adds zero. These overlapping diagnostics do not change the acceptance criteria.

## What if we could choose per question?

With the labels supplied to the evaluator, keep just the best prefix **for each question**, including zero, among the live purchases for that question. Never reduce source correctness relative to its compact answer. Break F1 ties by better source and then fewer calls. Freeze this choice when the articles are resampled. This gives a concrete selection among the recorded possibilities. It cannot run without knowing the outcomes and is not an optimum over all allocations.

| Reader | Full checks | F1 | Source | Late retrieval | Late locator | Joint draws, strict / one point |
|---|---:|---:|---:|---:|---:|---:|
| Equilibrium | 583 | 87.31 | 93.36 | 66.49 | 52.06 | 5,012 / 5,605 |
| One update | 579 | 87.14 | 93.41 | 67.33 | 52.06 | 5,049 / 5,646 |
| Independent gains | 576 | 87.05 | 93.36 | 66.83 | 52.00 | 4,811 / 5,599 |

[All calculations](../results/switch_limit_witness.csv) · [Anonymous runs of the pass criteria](../results/switch_limit_runs.npz). The 583 checks belong to 544 of 2,048 requests. That label-assisted selection clears both standards on the original queue, and exceeds the ceiling for changing the stopping point alone on the one-point draws. It demonstrates that useful checks are dispersed through the order. The gap cannot be sold as a saving. Training a reliable predictor of those improvements, preserving enough evidence on hard questions and paying for that predictor are separate challenges. No clock or inference claim follows from this analysis.
