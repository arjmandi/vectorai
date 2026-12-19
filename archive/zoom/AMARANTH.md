# Can we batch an adaptive reader before knowing what it will read next?

[One compact proposal](evidence/CHERRY.md) · [Sequential rule](src/lychee.py) · [Single-call reference](src/guava.py) · [Required timing](GOALS-UPDATE.md)

A literal priority queue can require 1,535 round trips to the reader for a 2,048-question batch. We want to issue many purchases at once while knowing that every one is necessary, even if follow-up priorities increase. Scheduling must never consult an unpaid answer. This is an implementation study on two already studied queues. It does not evaluate answer quality anew.

## Frozen policy

Use the single-location CHERRY primary. Spend the same budget in whole calls. A question initially offers its calibrated missing word overlap times 1.5. Its first paid location maximizes the weighted source prior. After each full read, update the score, posterior and next displaced-answer offer by the original trade rule. Its positive second call has multiplier 1. Each later call has a quarter of the preceding multiplier. A nonpositive bid ends that question. Ties across questions go to the earlier original index. Within the question use the original lowest-index convention. For delivery use return rule 914. Apply the same rule to the entire queue even if some or all of it is exhausted.

Use a separate callback to return only the requested packets, word confidence and validity for paid locations. Recompute the paid posterior on those packets. The cost of the sequence is the number of opened cells. Compare purchased cells, their per-question order, depth, incumbent, paid posterior, eventual source and selected answer against the recorded single-call trajectory at every scheduled allowance. Require the exact same purchased set, including in tie tests. Physical dispatch order can differ between questions.

## Methods and checks

* A conservative bound uses only the number of possible remaining calls. No question can use more than eight.
* The credit bound uses the maximum location weight still available and the fixed decay at each future depth.
* For the primary bound, also use the mass remaining after each possible set of purchases. Drop future charges and the negative term in the bid. Maximize the weakest intervening offer over legal removal paths. This can only open more possibilities for future calls in the upper bound. Do not materialize any hypothetical responses.
* Use the resulting upper bounds on successive priorities to commit the largest certified set of currently visible actions in each round. Also check a cheap bound that subtracts the largest possible prior masses independently of which future location is paid. Count scheduling rounds and their sizes, including the small tail. A dispatch round can contain many physical minibatches.
* Cross-check against a separate, literal queue on arbitrary small arrays, including ties, increasing priorities, early stops and idle budgets. Verify the subset bound by exhaustive small permutations. Compare all four strategies on both queues at 960, 1,280, 1,472, 1,504, 1,535, 1,664 and 1,775 calls. Use 1,535 as primary. Check the credited upper bounds against every continuation of the recorded paths after scheduling is complete. Repeat each export from its inputs.

Allocation tests replay paid values through the restricted callback. A live timing claim requires actually computing them in the chosen batches. Account separately for the device's padding, numerical differences, writing, retrieval, tentative answers, verification, source copying and delivery. A reduction in dispatch rounds is not a reduction in paid reads or a service speedup.
