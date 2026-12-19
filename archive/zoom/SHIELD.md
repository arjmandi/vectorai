# Can we protect the hard questions before we know which ones they are?

In the [arrival-order study](evidence/SENTRY.md), nearly two thirds of the expected mismatches on the six transfer collections fell among the 5.2% of requests for which the winning passage came after position four. The overall limit still held. The [single hidden case example](THEORY.md#602-a-hidden-late-mistake-can-cost-almost-a-full-read) shows the cost of protecting a rare group. We now ask whether verified answers can make the next check cheaper, with a precise promise to that group.

## The new contract

Keep the same eight candidates and exact complete answer on each question. Run the same feedback order regardless of who might win. Its full order is a deterministic function of the completed observations. A **late** case is one whose winning address first appears after the fourth inspection in this order. The service learns this designation on a full read. A reply is wrong here if it differs from exhaustive reading.

For each stream, require both of the following with probability at least 95% over new private audits.

1. At the end, no more than one percent of all requests have received a different address.
2. **At every prefix**, no more than five percent of late requests so far have received a different address. A prefix with no late requests satisfies this automatically.

The second denominator includes every late question, including ones whose answer was never verified. It can be unknown to the service throughout. Only the arithmetic of the proof can use that hidden quantity. Do not divide by the number of cases the system happened to recognize as late.

## How to spend an audit

Keep the previously estimated thresholds and discovery counts for the whole population. Spend half the failure probability on its integer certificate. Spend the other half on a second counter. Every completed answer known to be late increases a running count. Increase the room for unchecked late errors as a function of that count. Use an exponential waiting-time argument to make the probability cover all prefixes even if earlier results change what is offered or which question arrives next.

One independent uniform integer can implement both checks. Inspect the remaining answers whenever either check requires it. Advance each counter only on discrepancy checks its own coin would have triggered. The second counter advances only on a late discrepancy. Complete every answer after either counter is exhausted. This construction allows a request to help both guarantees at once.

Related approaches include [confidence sequences](https://arxiv.org/abs/1810.08240) for data-dependent stopping and [selective verification](https://arxiv.org/abs/2602.17633) when complete outcomes are costly. We use the [memoryless property of exponential random variables](https://www.rle.mit.edu/rgallager/documents/Poisson.pdf#page=4) to connect changing check rates to a single finite tail. The proposed spending rule is an investigation of this particular task.

## Comparisons

Use the identical archived streams, study boundaries, ranker and decisions from [the previous comparison](SENTRY-STREAM.md). They are familiar. No method is selected on their labels. The primary panel is still the first four transfer collections, separately protected and then weighted by question for cost. Show each of the six transfer sets and two familiar controls separately.

- **Main.** Limit the late counter to two detections. Begin offering once at least nineteen verified late cases have been completed. Before this there is insufficient credit for even one unknown late mistake under the new rule. Also test one, four and eight detections. Include a variant that starts at the first request and one that waits until the late audit probability drops below three quarters. At two detections, also protect late cases at 1%, 2% and 10%. Begin offering as soon as the corresponding allowance first reaches one.
- **Controls.** Keep the original overall-only rate as a direct replication. Test its tighter version with no late guarantee. Hold the late rate constant at the first permitted value as a conservative alternative. Include the benchmark that knows the final number of late requests in advance and uses an exact integer certificate on the fixed subgroup. This oracle needs future information and its guarantee applies only at the end. Include completing all requests and record the cost of the new restrictions.
- **Checks.** Test exact rational inequalities for each rate used. Verify small streams by independent enumeration of coin histories. Compute the expected work and the expected overall and late discrepancies by propagation on the fixed transcripts. Give one seeded realization per workload using 1022263 plus the same stream index as before. Report the largest excess over the prefix allowance for this realization. Count actual calls and tokens. Preserve any breach, disclose if the gain vanishes, and keep the distinction between answer agreement and correctness.

This test concerns robustness and cost. It makes no claim about how much of a book the field recovers.
