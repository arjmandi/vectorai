# Can we protect the questions where the winning evidence arrives late?

**Yes, but the first rule consumed almost all the savings.** Across six familiar collections, the chance of sending a different address to someone in that group fell from **5.85% to 0.23%** on average. Expected work rose from **5.10 to 7.84 reads out of eight**. Even knowing the size of the group in advance and checking the group promise only at the end cost 6.99 reads with the comparison rule.

[Plan](../SHIELD.md) · [Proof](../THEORY.md#603-a-finite-time-uniform-bound-when-the-group-is-hidden) · [Original policy](SENTRY.md) · [Expectations](../results/shield_stream.csv) · [Realized costs](../results/shield_draw.csv) · [Exact rates](../results/shield_rates.csv)

## Why the guarantee is difficult

In the existing eight-passage reader a late question is one where the eventual winner comes **after the fourth purchase**, in the order chosen by the reader. A short reply can be wrong without ever knowing that the question was late. The percentages above use all 1,576 such questions among 30,291. A service that reports only the cases it chose to complete would miss exactly the mistakes of interest.

We kept the existing feedback model and its proposed stopping rules. We asked for two promises on each deployment.

- At the end, no more than one percent of all delivered addresses may differ from the full reader.
- At every point in the queue, at most five percent of the late questions so far may have received a different address.

The chance that either fails is at most 5% for a given deployment under fresh private checks. The group must be defined in advance, and the proposed answer, full answer and membership must be fixed before drawing each coin. Later questions can depend on the past. This is agreement with a reader that may itself miss the intended answer.

For example, after fully checking 19 late questions we can afford one unobserved late mistake. Those 20 together would bring the fraction to five percent. More completed late questions allow more room. We convert this room to a required probability of checking. One random draw per request covers both rules. If the second check discovers two late mistakes, we switch to complete answers for everyone remaining. The proof couples the total exposure on missed cases to the sum of two independent exponential waiting times. That single bound covers every possible stopping time.

## Cost by collection

All costs are mean reads on the fixed trajectories, averaged over the verification coins. **Overall** is the previous method. **Tight** spends only half its probability allowance on the original final limit. **Known** gives the tighter method advance knowledge of the late population size and adds a final group limit. **Both** uses the two guarantees above. **Fixed** holds the group checking probability at its first permitted value. Only the last two columns of reads provide both promises as stated.

| Collection | Late / all | Overall | Tight | Known | Both | Fixed | Late disagreement, overall → both |
|---|---:|---:|---:|---:|---:|---:|---:|
| DROP | 181 / 1,260 | 5.78 | 5.93 | 6.24 | 7.19 | 7.86 | 1.71% → 0.63% |
| DuoRC | 149 / 1,499 | 5.71 | 5.85 | 6.49 | 7.27 | 7.86 | 1.99% → 0.59% |
| RACE | 77 / 646 | 6.05 | 6.24 | 7.15 | 7.57 | 7.85 | 0% → 0% |
| RelationExtraction | 27 / 2,122 | 2.99 | 3.26 | 7.75 | 7.89 | 7.89 | 10.87% → 0.38% |
| **First four** | **434 / 5,527** | **4.72** | **4.92** | **6.99** | **7.52** | **7.87** | **2.07% → 0.49%** |
| TriviaQA-web | 531 / 7,785 | 5.00 | 5.12 | 6.61 | 7.97 | 7.99 | 3.50% → 0.08% |
| SearchQA | 611 / 16,979 | 5.27 | 5.33 | 7.17 | 7.88 | 7.98 | 10.58% → 0.18% |
| **All six** | **1,576 / 30,291** | **5.10** | **5.20** | **6.99** | **7.84** | **7.96** | **5.85% → 0.23%** |
| SQuAD control | 236 / 10,570 | 2.81 | 2.89 | 6.94 | 7.93 | 7.96 | 11.16% → 0.12% |
| AdversarialQA control | 367 / 3,000 | 5.86 | 6.00 | 6.41 | 7.36 | 7.94 | 2.06% → 0.54% |

The primary comparison covers the first four, each with its own limit. Aggregates weight each question equally within its population. The original expectations were reproduced. Small differences from independently rounded rows are expected.

## What failed and what we can change

1. **The service stopped trying.** On TriviaQA-web and SearchQA the probability of shutting down early exits before the end rounded to 100%. The first rule can never reopen them. Even the variant that waits for group checks to cost less than three quarters of its proposals still required 7.76 reads across all six.
2. **Larger allowances helped a little.** Applying the same two-discovery method with a group limit of 1%, 2%, 5% or 10% gave 7.99, 7.95, 7.84 and 7.60 reads respectively. At 5%, varying the discovery count from one to two, four or eight gave 7.91, 7.84, 7.86 and 7.84. We need a way to resume early answers after further verification.
3. **Agreement and correctness diverged.** On the six sets, the old policy got mean answer F1 of 47.05 overall and 21.78 in the late group. The new one got 47.01 and 20.89. The full reader got 47.01 and 20.88. The new protection brought answers closer to the teacher without making them better against references. It saved only 1.88% of reader tokens.
4. **The limit can fail on a particular draw.** The seeded main policy had ten different answers across the six collections, seven on late questions, and no violation in any of the eight streams. An alternative using a single discovery exceeded the group allowance on RelationExtraction by one. The original overall-only rule exceeded its own allowance by two on DROP in this new draw. A per-deployment confidence statement does not promise every row or every random draw will succeed.

The evaluation prices missing and purchased observations from existing trajectories. No time for feature extraction, forecasting, control or fresh model computation is measured here. These are engineering and scientific diagnostics on known data. The proof applies under the stated assumptions to unseen streams.
