# Does the advantage survive rebuilding the queue?

**The two-call cap keeps its lead over the best fixed mixture.** Its 2.69-point gain has a 95% interval of **[1.06, 3.48]** when each of 10,000 paired article samples chooses its own recipients. It still falls 0.77 points short of the required overall answer score. Rebuilding the queue changes how sure we are about each estimate.

[Question](../GUAVA.md) · [Earlier conditional results](PAPAYA.md) · [Proof](../THEORY.md#981-exact-allocation-with-repeated-requests-and-rising-priorities) · [Second queue](../results/guava_check_paired.csv) · [First queue](../results/guava_tune_paired.csv)

## Why reschedule?

Suppose a draw contains many more difficult questions. Carrying forward the original decisions can spend too much, even when competitors are allowed exactly that higher cost. We now reset the limit in each sample to its original price per question, rounding down to a whole call. Copies of the same request take consecutive turns when tied. Every choice still uses only information available at purchase time. Both analyses reselect the best fixed alternative and mixture from 54,516 entries in each paired draw.

At 0.75 reads on the second queue the two-call cap changed the number of paid reads relative to the old calculation in 9,945 of 10,000 samples. The mean absolute change was 56.87 calls. On average 2.74% of requests changed depth and absolute F1 moved by 0.46 points. For the original uncapped ordering F1 moved by 1.22 points on average. All original point estimates were reproduced.

## Paired F1 gains over the strongest fixed mixture

| Second queue, 2,048 questions | F1 | Gain | Earlier 95% | Reallocated 95% |
|---|---:|---:|---:|---:|
| Original ordering | 79.63 | −2.05 | [−4.38, −0.67] | [−5.12, −0.17] |
| Selected on tuning | 80.81 | −0.87 | [−3.14, 0.56] | [−3.39, 0.68] |
| Cap of three | 82.85 | +1.17 | [−0.51, 2.13] | [−0.82, 2.18] |
| Cap of two | 84.37 | +2.69 | [1.24, 3.50] | **[1.06, 3.48]** |
| Cap of one | 83.42 | +1.74 | [0.66, 2.31] | [0.71, 2.23] |

On the first queue, the three-call cap's earlier lower bound of +0.005 became −0.51. The two-call cap retained a positive gain of 2.51 [1.39, 3.21], but missed the low-locator target. On the second queue the same cap beat a rescheduled shuffled order by 4.12 [2.91, 5.04]. Against eight reads it lost 1.77 F1 [−3.36, −0.46]. On the 27 low-locator cases the change of +3.45 [−18.33, 23.54] still allows substantial harm.

## Audit and decision

For 43 policies, both orderings and both queues, every draw passed the payment boundary check. We verified the event sequence against literal service on three samples per combination and tested tied, rising, interrupted and empty paths separately. All 10,000 draws had defined denominators in both subgroups. The result remains exploratory. The same familiar development requests and shared reader work preclude a transfer or wall-clock claim. Future policies should compete for each **next** purchase and face the same reallocation check.

[Second allocation](../results/guava_check_allocation.csv) · [First allocation](../results/guava_tune_allocation.csv) · [Code](../experiments/guava.py)
