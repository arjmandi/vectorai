# Can we choose which questions deserve another four layers?

**Yes. On 1,959 questions at half the original transformer work, adapting to each request beat the best fixed mixture by 7.67 exact F1 points [5.67, 9.48].** It still lost **10.39 points** to the full reader. A simpler adaptive method looking only at immediate gain had the same score. The first tested budget at which the primary method came within one point of full depth was three quarters.

[Locked plan](../RUNGS.md) · [Reader](TALLY.md) · [Theorem](../THEORY.md#531-how-much-is-the-right-to-make-another-decision-worth) · [All scores](../results/rungs_scores.csv) · [Intervals](../results/rungs_effects.csv) · [Calls and audits](../results/rungs_charges.csv) · [Limits](../results/rungs_limits.csv)

## How we placed a value on more reading

Give every question four layers. A continuation buys the next four layers on the entire question and passage, including all overlapping windows. After layer eight we can stop or buy the last four. Allowance is a hard limit in each queue. The unit is an input token through four transformer layers. This includes repeated words and questions. Padding, attention's quadratic term and time spent deciding are additional costs.

For the first continuation estimate the expected immediate gain $a$ per unit and the distribution of the next price $B$ we could discover. A queue can spend its remaining allowance on something else if the new opportunity turns out poorly. The highest price worth paying to enter solves

$$h=a+E[(B-h)_+].$$

With gain 1 now and equally likely later gains of 0 and 4, the entry price is 2. At that price the certain first-step deficit of 1 is covered by the expected surplus from the favorable second step. Committing to both steps in advance would yield just 1.5 per purchase. We use held-aside training questions to learn both forecasts. The score for fitting prices the number of predictions against twice the number of hits. The final grade is the actual ratio over all answers.

## Results at five budgets

The [fixed comparison](../results/rungs_frontier.csv) can choose the best random mixture of any of 18 operating points *after* seeing validation grades. It cannot change that mixture for individual questions. The rightmost column allows a different mixture of the three count-based exits for each question, knowing its true grades, with a single pooled allowance. It is an upper bound specific to those exits.

| Actual work | Stop at 4 / 8 / 12 | Fixed F1 | Adaptive F1 | Perfect information limit |
|---:|---:|---:|---:|---:|
| 39.97% | 1,368 / 587 / 4 | 43.66 | 50.35 | 64.29 |
| **49.95%** | **773 / 1,165 / 21** | **53.39** | **61.05** | **77.10** |
| 62.41% | 236 / 1,605 / 118 | 65.17 | 67.81 | 77.54 |
| 74.94% | 50 / 1,329 / 580 | 69.59 | 70.70 | 77.54 |
| 87.42% | 3 / 740 / 1,216 | 70.52 | 71.21 | 77.54 |
| Full depth | 0 / 0 / 1,959 | 71.45 | 71.45 | 77.54 |

The first five limits use the exact work of that row. The upper bound stops rising because some correct answers at earlier layers would change for the worse later. With foreknowledge they need never be revised. The last row repeats the unrestricted maximum. This value is already attainable with a smaller pooled allowance **in the fractional upper-bound calculation**.

## What did the additional forecast buy?

At half work the primary policy spent 802,329 of the 1,606,398 full units. Sending the selected cases directly to twelve got 53.94 F1. Forecasting current error gave 57.54. Prioritizing uncertain answers reached 57.68. The primary beat these by 7.12 [4.91, 9.47], 3.51 [1.31, 5.72] and 3.38 [1.23, 5.51] points. The ten simultaneous intervals here use 10,000 paired resamples of passages with their already chosen routes.

The important competitor is **predicting just the immediate gain**. It too reached 61.05. The interval for the difference was [−0.14, 0.14]. Estimating the reserve in advance gave 61.06. Filling a hole with a cheaper purchase gave 61.13. Spending almost all extra credit to reach the middle layer gave 61.20. At this budget a second decision often had very little money left to direct.

At half work the adaptive method scored 83.51 on empty answers, 48.81 on single answers and 57.01 on multiple answers. The corresponding full-depth figures were 84.93, 61.16 and 70.20. A shared-depth read that stops at layer four has just 35.41 overall. The first view is the bottleneck. Ranking weak early replies by benefit can only partly repair it. Once a depth was fixed, the two [display expansions](../results/rungs_changes.csv) retained every quotation. Changing depth mid-display would require a separate rule.

## What is actually guaranteed?

Under the stated conditional model we bounded the loss of the sequential price rule against the best causal use of the queue by one opportunity in expectation. This [bound](../THEORY.md#532-a-hard-queue-budget-costs-at-most-one-opportunity-under-the-model) presumes correct conditional forecasts for a linear reward. It does not bound an error in exact F1 caused by a poorly trained early reader.

We can [recover the same serial decisions](../THEORY.md#533-the-sequential-order-can-be-recovered-in-logarithmically-many-parallel-rounds) with a logarithmic number of parallel batches. Compute a group of new visits which must be reached even if each reveals a valuable next visit. Then use only those revealed values to expand the group. In the four primary queues at half work we needed **eight rounds each** to reveal 306, 305, 313 and 262 new opportunities. These are rounds for acquiring prices, excluding the initial read and terminal replies. All agreed with the serial order and survived masking unseen values. At one question per queue half the allowance could never buy a continuation. With 32 per queue the result was 60.15 F1. With 128 it was 61.11.

The [decisions](../results/rungs_lock.csv) were fixed before this reader was graded on the public split. The numerical experiment masks already computed observations. The same number of layers in several small batches may be slower than in a few large ones. No twofold wall-clock improvement follows from this evaluation.
