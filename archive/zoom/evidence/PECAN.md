# Can we audit an adaptive reader without first buying every answer?

[Plan](../PECAN.md) · [Proof and counterexample](../THEORY.md#1012-which-replies-must-an-audit-acquire) · [Original policy](CHERRY.md) · [Uncertainty test](SUNDEW.md) · [First queue](../results/pecan_tune_cost.csv) · [Second queue](../results/pecan_check_cost.csv)

**One extra set of 191 responses sufficed to check all 10,000 resampled queues on the second panel.** At 1,535 full reads for 2,048 questions, 4,786 resamples required a response outside the observed path. A single inconvenient draw could affect as many as 232 question copies. The extra responses sit at 188 distinct questions. Across all draws, a copy can use the same response many times.

These are simulations on complete archived measurements. The policy sees its previous purchases and the priority of the next possible call. A separate checker has the complete table. We measure the number of cells that an audit of **these specified draws** must obtain under immutable replies. Live execution, accuracy and timing are separate experiments. Treat the results as exploratory.

## Where the savings come from

A first question may receive two reads on one draw and none on another. Compute the most work other questions could claim before its next read, using only bids already available. Buy that read if some draw must reach it. Repeat for all questions that qualify. This obtains precisely the responses used on at least one path. For example, if the original answer and one additional response cover every possible visited depth of a question in the specified draws, the auditor can stop there. A question with no qualifying draw needs no response.

| Full reads in the original queue | Extra cells on first queue | Extra cells on second queue | Draws outside original path on second | Additional rounds on second |
|---:|---:|---:|---:|---:|
| 1,472 | 209 | 191 | 4,821 | 19 |
| 1,504 | 204 | 194 | 4,787 | 24 |
| **1,535** | **201** | **191** | **4,786** | **20** |
| 1,775 | 151 | 173 | 4,781 | 19 |

For 1,535 calls on queue two, a rectangular table has 16,384 cells. The complete policy can actually reach 4,042. The audit needs 1,726 including the original 1,535. That is 10.53% of the rectangle, 42.70% of all reachable steps, or **12.44% extra** relative to the live count. Those three denominators answer different questions. Extra calls cannot be credited as a reduction in service time.

## What was independently checked?

- Two familiar sets of 48 articles each, four budgets, original and shuffled opening bids, and 10,000 paired article resamples plus each original queue. An independent [priority queue](../native/pecan.cpp) compared the exact question, copy number and step of **251,342,898** purchases with the order reconstructed from the shorter tables. No disagreement. A separate indexed replay gave identical bills and three integer signatures per draw. Both runs reproduced the tables.
- The [small checks](../tests/test_pecan.py) cover 405 exhaustive combinations of two-request inputs and allowances, 137 randomized examples, absent, repeated and exhausted requests, rising priorities and a deliberate missing cell. Counting copies incorrectly fails even for one question and two tied bids.
- The bound repeating the current priority is loose. At 1,535, the first and second panels took [23](../results/pecan_tune_waves.csv) and [20](../results/pecan_check_waves.csv) audit rounds. Seeing all future priorities would reduce both to two. That requires privileged information. Test [certified upper bounds](AMARANTH.md) on the separately locked [live decisions](../CASHEW-CHECK.md). The principal limit is the assumption that an observation is unchanged when repeated in a different batch.
