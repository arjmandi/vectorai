# Can we guarantee one full read on average?

**For a known batch, yes. The answer quality test narrowly failed.** The new scheduler spent exactly one full read per question on average on every original panel and every resampled queue. All four quality means met the target on 30,000 questions. The lower estimate for overall F1 was −1.064 points compared with the limit of −1.000. The other three lower quality checks passed. None of the 18 large-queue alternatives passed all five checks.

[Design](../CAPACITY.md) · [Scheduling proof](../THEORY.md#731-a-single-price-that-enforces-a-queue-budget) · [Earlier independent decisions](ACCORD.md) · [Rebuild](../REPRODUCE.md)

## Who actually got the reads?

Of 30,000 questions, 7,890 used only an inexpensive proposal, 18,348 got one full read, 3,762 got several and 69 used all eight. One initial proposal per request was required. The scheduler compared the need to begin reading one question with the need to continue another. It used the remaining capacity of each unfinished question to prove which calls could proceed in parallel. Across five panels the released calls and final choices of all 22 adaptive alternatives matched an independent ordering of the complete recorded paths. That second calculation had access to every response and was used for verification only.

The main rule combines how far a small proposal might be from correct with how much the full reader could help. After a search it increases the final score of replies with poor initial locator rank by 11 and those with poor initial retrieval rank by 1.5. This protects the two types of difficult questions separately.

Of 480 low-locator cases, the queue bought the true source 338 times and kept it 292 times. The preceding [independent policy](ACCORD.md) had bought 326 and kept 258. Giving the queue the previous policy's final vote would have kept only 266. At identical purchases the new terminal vote gained **3.71 F1 points [2.30, 5.56]** on this difficult group and lost **0.18 [0.11, 0.25]** overall. The queue also had 1,850 additional full calls compared with that independent policy.

[Service receipts](../results/capacity_actions.csv) · [Verification](../results/capacity_audit.csv) · [Retained sources](../results/capacity_stages.csv) · [Paired changes](../results/capacity_paired.csv)

## Why rescheduling changes the conclusion

The primary result pools three separate 10,000-question queues. We resampled articles 10,000 times within each panel. Repeating recorded decisions changes the number of full reads that would be needed. Rescheduling each replica keeps the budget but changes the answers. In each column use the adverse percentile, the first for quality and the 99th for cost. Quality changes are points against the original eight-read rule.

| Test | Level | Change | Frozen calls | Reallocate |
|---|---:|---:|---:|---:|
| F1 | 84.82 | −0.665 | −0.939 | **−1.064** |
| Correct source | 91.41 | +0.233 | −0.092 | −0.118 |
| Late retrieval F1 | 69.28 | +3.825 | +0.874 | +0.861 |
| Low locator F1 | 59.12 | +3.664 | −0.409 | −0.509 |
| Mean full reads | 1.000 | | **1.052** | 1.000 |

Using quality uncertainty from the frozen calls and the spending guarantee from reallocation would create a false pass. An easier terminal rule that halved the vote and reduced the rank bonuses improved overall F1 to 84.94, with a lower change of −0.937. The corresponding lower change on low locator was −1.374. Retaining those answers still competes with the overall score.

[Reallocated estimates](../results/capacity_intervals.csv) · [Reallocated checks](../results/capacity_decision.csv) · [Frozen checks](../results/capacity_frozen.csv) · [Reason for separate budgets](../THEORY.md#733-reallocate-inside-an-article-bootstrap)

## How much does batching matter?

We also split each original panel into consecutive smaller queues, with no article identities given to the scheduler. Each row spent one full call per question on average. These are sample means. A lone question purchases the highest-priority first address and cannot borrow a second call.

| Maximum queue size | Word F1 | Correct source | Late F1 | Low locator F1 |
|---:|---:|---:|---:|---:|
| 1 | 82.79 | 88.19 | 58.82 | 40.67 |
| 16 | 84.48 | 91.22 | 68.20 | 58.09 |
| 128 | 84.73 | 91.40 | 69.15 | 58.78 |
| 1,024 | 84.81 | 91.41 | 69.22 | 59.17 |
| 10,000 | 84.82 | 91.41 | 69.28 | 59.12 |

The single-question policy retains the same rank-based purchase rule. The strongest fixed one-read choice scores 84.07 overall. A fair general claim cannot rely on beating only the weaker single-question policy.

At the largest size the primary needed 51, 51 and 53 synchronized rounds. First batches had 1,250 calls each. A total of 617 calls ran in rounds with fewer than 32 purchases. Parallelism and the price of waiting for a queue belong in an actual speed measurement.

[All group sizes and prices](../results/capacity_summary.csv) · [Batches](../results/capacity_batches.csv) · [Round sizes](../results/capacity_rounds.csv)

## A larger fixed comparison

Give fixed methods all 384 new decisions, bringing the menu to 6,345. Its least costly mixture meeting all four **observed** quality limits averaged 2.2206 calls on the original pool. Its exact optimum uses five entries and meets all four inequalities at equality. The adaptive rule reaches those observed limits at 1.000 call. The fixed mixture required **2.22 times as many full evaluations**. A secondary budget of 0.9375 also passes the four means with a −0.965-point overall change. Neither qualifies under the uncertainty rule.

At equal work, for each draw we let the fixed mixture maximize overall word F1 without group constraints. The last column gives the adaptive advantage and paired 95% interval.

| Queue | F1 | Minimum fixed work at four means | F1 advantage at one call |
|---|---:|---:|---:|
| Original 1 | 84.59 | 2.668 | +0.44 [−0.02, 0.78] |
| Original 2 | 84.10 | 1.913 | +0.85 [0.47, 1.23] |
| Original 3 | 85.77 | 1.936 | +0.94 [0.41, 1.32] |
| **Original pooled** | **84.82** | **2.221** | **+0.75 [0.49, 0.97]** |
| SQuAD development | 84.13 | 1.385 | +0.25 [−0.24, 0.70] |
| AdversarialQA | 22.81 | 0.847 | −3.72 [−4.63, −3.02] |

Reducing the allowance to half a call widened the original advantage over the fixed menu to +4.52 [4.20, 4.79] points. The resulting 80.65 F1 was 4.83 points behind the original eight-read reference. The biggest relative improvement against a constrained competitor can come at an unacceptable absolute quality.

[Exact optima](../results/capacity_limits.csv) · [Mixture shares](../results/capacity_shares.csv) · [Equal work](../results/capacity_envelope.csv) · [Certificates](../output/capacity-fixed.json)

## The actual price of a proposal

At 5% of a full read per additional proposal, the new rule costs 1.050 full-read equivalents per question. That compares with 1.075 for the earlier independent [equilibrium proposal](DIVIDEND.md), 1.073 for the [proposal-skipping reader](PLEDGE.md) and 1.076 for the earlier [no-proposal alternative](RESCUE.md). For the new queue to cost less than all three under equal other costs, each additional proposal must cost below 7.58% of a full call. The best exact fixed mixture above uses positive depths only. Even before common costs, halving its cost requires the extra proposal and any other added work to fit within 0.1103 full-read units.

These costs exclude query embedding, index preparation, locator and scheduling overhead. The observations were archived. The primary verified approximately 173.27 input tokens per request. A single-thread scheduling time excludes the underlying verification. We have evidence for a firm batch capacity, substantial full-call reduction versus fixed reading on familiar data, and a remaining quality gap. We do not have a general twofold time saving or reliable transfer to adversarial questions.
