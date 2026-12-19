# Restoring exact scores while overlapping search and inference

[First failure](FIR.md) · [Retest plan](../CYPRESS.md) · [Grouping](../src/cypress.py) · [Device schedule](../src/cypress_device.py) · [Second-panel outcome](../results/cypress_transfer.csv)

**Preserve the blocks used for a projection even when the requests arrive in other groups.** That fix restored every numerical result from the serial version. On 2,053 other questions the median fell from 3.329 seconds to **2.006**, a factor of **1.66**. This is 1.33 times as fast as the previously accepted parallel version. The outputs are all inputs to a decision about which passages to read.

## The reason an apparently harmless reordering mattered

A word projection takes a matrix of question states. Previously the matrix had 4,096 rows at a time, except possibly the last block. Grouping by 128 whole questions changes the shapes. The mathematical product is the same. A numerical library may use different implementations or group the summands in a different order.

In [42 synthetic tests](../results/cypress_check.csv), regrouping identical half-precision inputs produced a difference in 18 tests. There were 271 differing vector entries and 7,920 gates. Of these, 7,820 gates were **inside** a group rather than at its last row. Handling only the last word of each question would not suffice. The corrected procedure agreed on every vector and gate in all 42.

The new queue tracks two independent units. The search encoder accepts blocks of 128 requests. A second queue holds the pending matrices of wordpieces and sends the next 4,096 rows for projection as soon as possible. Rows that straddle two requests or two projection groups are copied back in their original order. After the final partial matrix has been handled, every position has been consumed once. Other host threads can meanwhile work on search rankings or earlier neighborhoods.

## Direct measurements

We used one complete execution of each method on a 157-question pilot with a short last block. The first collection had 2,177 passages. The second had 2,020. Each timed panel had three repeats per method after warm-up. Selection used only the pilot and first panel. All times include waiting for the host threads and accelerator. The document preparation cost and later reader decisions are separate. No reference answer was required.

| Schedule | First 2,048 questions, median seconds | Second 2,053, median seconds | Second range |
|---|---:|---:|---:|
| Original serial | 3.192 | 3.329 | 3.319–3.339 |
| Four workers on neighborhoods | 2.549 | 2.672 | 2.670–2.682 |
| Streaming, one worker | 1.976 | — | — |
| Streaming, three workers | 1.883 | — | — |
| **Streaming, five workers** | **1.881** | **2.006** | **1.997–2.021** |
| Encode first, one worker | 2.209 | — | — |
| Encode first, three workers | 1.891 | — | — |
| Encode first, five workers | 1.895 | — | — |

The five-worker variant won selection by just 0.002 seconds over three workers. We can conclude that overlapping the stages helped on both measured workloads. The small difference among several close schedules does not identify a universally best thread count.

All 18 arrays matched in **41 executions**. There were 1,040,984 checked entries per pilot execution, 13,641,213 per first-panel execution and 14,215,658 per second-panel execution. The original fingerprints from the earlier study also matched on the pilot and first panel. This verifies the actual inputs to subsequent decisions on this device. Fresh policies can use the same faster implementation. A direct timing of complete services is still required.

[First-panel choice](../results/cypress_choice.csv) · [Pilot verification](../results/cypress_pilot_equal.csv) · [First-panel checks](../results/cypress_tune_equal.csv) · [Second-panel checks](../results/cypress_check_equal.csv)
