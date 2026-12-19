# Can a better stopping rule possibly halve the work?

**On the first four collections, no, under the two promises and the current way of reading.** Even an unrestricted choice of when to stop must spend at least **5.97 of eight reads** in expectation. Keeping the current earliest offers raises the limit to **6.80**. If the reader can obtain evidence about a hidden answer without buying it, the conclusion can change.

[Question](../CURTAIN.md) · [Proof](../THEORY.md#610-how-many-answers-can-possibly-leave-before-the-last-check) · [Exact bounds](../results/curtain_stream.csv) · [Intermediate calculations](../results/curtain_prices.csv) · [Checks against 216 observed costs](../results/curtain_check.csv)

## The condition that matters

Suppose that, for any request, the last inspection can still reveal a score high enough to win. Changing it would leave all the reader's cheap information and all seven earlier replies unchanged. Allow that to happen on any subset of the stream. Require a decision after at least one observation with no free access to skipped answers. Use the same inspection order, which can react to replies but is independent of the verification coins. An answer must be a purchased address.

The guarantees must work for every possible list under those assumptions. With at least 95% probability, at most 1% of all answers at the end can differ from complete reading. In the strictest version, at most 5% of the questions with a late winner can differ at **every prefix**. A late winner appears after the fourth inspection.

Imagine an initial stretch of questions in which the full winner is always early. If we could skip the last position on one particular question with probability 30%, consider changing its last score to a winner. That question is now the only member of the late group. In those same 30% of cases the reader cannot tell what happened and must be wrong. This would violate the 5% confidence allowance. Every question in this stretch therefore needs its last position checked with probability at least 95%, even if it is easy. Buying one position otherwise still requires at least 7.65 reads on average.

The proof extends this reasoning to groups of questions and uses the order in which the late cases arise. When some mistakes are permitted, consider just enough changed last scores to exceed the limit. The probability of skipping **all** of them together is at most 5%. Counting every subset of that size gives a bound on the mean number of early replies without assuming that those decisions are independent. Separately, a correct answer must normally pay to reach the original winner. Combining both constraints yields the table.

## Minimum expected reads

These numbers are **lower bounds**, rounded for display. A value above four rules out a twofold reduction against eight. A smaller value does not show that the saving is attainable.

| Stream | Requests | Overall only | Both at end | Group at every prefix | Group at every prefix with current earliest offers |
|---|---:|---:|---:|---:|---:|
| DROP | 1,260 | 3.0349 | 3.4888 | 5.0317 | 6.3612 |
| DuoRC | 1,499 | 2.7131 | 3.6445 | 5.0289 | 6.4500 |
| RACE | 646 | 3.7768 | 4.5346 | 6.0089 | 7.0274 |
| RelationExtraction | 2,122 | 1.8867 | 6.4412 | 7.1803 | 7.2311 |
| **First four** | **5,527** | **2.5935** | **4.7868** | **5.9701** | **6.7971** |
| TriviaQA-web | 7,785 | 1.7602 | 2.2656 | 3.4234 | 4.9260 |
| SearchQA | 16,979 | 1.6751 | 2.1613 | 3.1184 | 5.2423 |
| **All six** | **30,291** | **1.8645** | **2.6671** | **3.7171** | **5.4447** |
| SQuAD control | 10,570 | 1.2593 | 2.5414 | 4.0632 | 4.5241 |
| AdversarialQA control | 3,000 | 2.2613 | 2.6750 | 3.7806 | 5.7617 |

The first three columns of costs allow an early exit after any purchase. The last allows a choice from the earliest moment that **any** of the original controller states could make an offer on each request. It can ignore the actual state and freely delay that offer. Fictional access to extra choices can only make the lower bound more generous. The actual reader cannot choose the state it would like.

For the first four, the [two-discovery policy](SHIELD.md) averaged 7.525 and the [restart policy](RESUME.md) averaged 7.702. At their current earliest offers the first policy has at most 0.728 reads per request left to save. On the six, the analogous limits are 7.841, 7.523 and 5.445. Even with complete freedom to change stopping times, tightening the group limit from 5% to 2% would raise the six-set bound from 3.717 to 4.913.

## What to do differently

- **Science.** Give the reader real information that excludes some late winners. An exact upper bound can do that. A learned confidence estimate can save money under distributional assumptions, but it does not by itself rule out an unseen change.
- **Architecture.** Change what an inspection reveals. For example, an index could disclose a bound on a block of addresses or purchase a selected score directly. The argument here is for a prefix reader in the specified order. Changing the order also changes which questions belong to the late group. A separate definition based on the source task is needed for a fair comparison.
- **Engineering.** Measure the construction and use of the index. The current bounds count purchased scores only. Wall time, batch utilization, the cost of checking and the accuracy of the exhaustive reader remain separate.

Every comparison in the [verification table](../results/curtain_check.csv) met its corresponding bound, including stricter and looser group limits. We excluded the control that knows the final number of late members, because changing the hidden scores could change that advance information. All eight streams have been examined before. The guarantee and the impossibility statement are conditional mathematical results, and the numerical evaluations are on these specific workloads.
