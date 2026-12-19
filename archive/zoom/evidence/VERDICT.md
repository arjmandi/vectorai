# Can we price the answer that will actually be returned?

**The decision to stop was nearly settled inside the model. Choosing which quotation to give the reader remained a larger problem.** On 30,000 prior questions the new policy spent 1.694 reads per question and reached 84.92 answer F1. Using the old scoring rule at exactly the same purchases raised F1 to 85.41. The new policy did not earn a speed claim or pass the stronger quality test.

[Design](../VERDICT.md) · [Derivation](../THEORY.md#676-lower-and-upper-break-even-prices-for-the-final-answer) · [Previous reader](FUSION.md) · [Reproduce](../REPRODUCE.md#he-price-the-quotation-returned-to-the-reader) · [Acquisition hashes](../results/verdict_service.csv)

## How much doubt remains about stopping?

We asked what one check might earn and what two checks could earn if the reader could decline the second one after seeing the first result. Each gain is per expected read. Either sets a lower limit on the best possible gain per read. An upper limit gives every future check the benefit of the doubt, allowing for the most favorable changes in the probabilities after an observation. A tighter upper limit also allows the initial favorite to lose credibility. If the two-step gain exceeds the price, buying something is profitable in this model. If the tighter upper limit is below the price, stopping is optimal. In the gap the two-step reader stops without a proof.

The design selected a price of 0.00464534, with weights of 1, 3, 9 and 11 for neither difficult group, late only, hard only or both. The weights apply to each possible address according to its two known ranks. The reader never sees the true group label. The neural forecast predicts what an unseen reply might say using fifteen possible outcomes. Every purchase reveals the chosen reply and pays its actual length. All results reuse [recorded answers](CROSSING.md) to different questions, with no neural service-time measurement.

| Question set | Purchases | Needed two-step lookahead to justify buying | Early exits | Certified with permanent favorite | Certified with revised bound | All eight bought |
|---|---:|---:|---:|---:|---:|---:|
| Original three | 50,817 | 36 | 28,949 | 28,596 | **28,895** | 1,051 |
| SQuAD development | 20,524 | 16 | 9,972 | 9,871 | **9,950** | 598 |
| AdversarialQA | 13,544 | 0 | 1,983 | 1,983 | **1,983** | 1,017 |

On the original collections, planning a second check changed the choice of address on 1,730 of the 50,817 purchases, including 671 first purchases. A single check was already profitable on 50,781 of those purchase decisions. **Only 54 of 79,766 visited decisions** still lay in the gap between the lower and upper prices. The conclusion concerns the existence of some profitable next step under the assumed response distribution. It gives no guarantee that the chosen step is best or that the predicted outcomes match reality.

The numerical replay includes all eight nonterminal depths even on paths that would have stopped. Across 348,560 such histories the largest computed violation of price ordering was below $1.2\times10^{-15}$. The largest reported gap between the best computed upper price and the supporting-line estimate of its minimum was below $10^{-15}$. These are floating-point diagnostics. Separate [fraction tests](../tests/test_verdict.py) check the same implementation against explicit subsets of second-step outcomes, an exact upper minimization and small posterior decision trees.

[Decision counts and numerical checks](../results/verdict_numerics.csv) · [All action receipts and elapsed controller times](../results/verdict_actions.csv) · [Prices and settings](../results/verdict_selection.csv) · [All 7,696 designs](../results/verdict_search.csv)

## Does more resolution help?

This experiment changes the detail in the **observation of a paid reply**. Two states record whether a score crosses nine. Five retain score bands. Fifteen add no overlap, partial overlap or equality of the two proposed character intervals. The model integrates the probability and reward in each cell before deriving the new action. The table holds the purchase price and premiums fixed at the primary setting. Re-choosing the price separately led both lower-resolution families to their exhaustive fallback on the design sample.

| Original 30,000 | Reads | F1 | Correct passage, % | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| Two states | 1.343 | 84.07 | 89.50 | 63.82 | 50.36 |
| Five states | 1.671 | 84.96 | 90.63 | 68.92 | 56.21 |
| **Fifteen states, primary** | **1.694** | **84.92** | **90.62** | **68.93** | **56.09** |
| Same purchases, remove weights for final choice | 1.694 | 85.32 | 91.22 | 64.06 | 38.90 |
| Same purchases, score the purchased replies directly | 1.694 | 85.41 | 91.18 | 67.91 | 54.91 |
| Previous source clock | 1.698 | 85.31 | 91.08 | 66.66 | 56.64 |
| Exhaustive reference | 8 | 85.48 | 91.18 | 65.45 | 55.45 |

Keeping five bands was enough for most of the measured benefit on these questions. Finer distinctions did not consistently raise F1. The two-state reader spent less and lost 5.09 hard points. On adversarial questions its mean F1 was 25.00 against 24.39 at fifteen states. This is a comparison of operating points. Neither image resolution nor the number of facts encoded in a book was varied.

**The final choice matters.** The primary policy returned an unread proposal 352 times. On 15,729 questions it kept the cheap answer after observing exactly the same interval. On only 51 did it reject a differing full answer at the chosen address in favor of its old proposal. It selected a new answer on the remaining 13,868. Direct scoring of the purchased replies improved the primary result by 0.491 F1 point [0.333, 0.652]. It helped 476 answers and hurt 294. When nothing was bought both rules returned the same score on this sample.

Removing both premiums for the final choice changed the selected answer code in 1,004 cases. Among the 480 hard cases it changed 152. The weights protected these difficult cases but cost average F1. Independent selection of the direct scoring rule retained the primary purchases. Its one-sided lower endpoint for hard F1 change was −2.80 points, below the permitted −1. A better average under the same observations leaves an important risk unresolved.

[All summaries](../results/verdict_summary.csv) · [Per-group returns and limits with hindsight](../results/verdict_returns.csv) · [Paired contrasts](../results/verdict_paired.csv) · [Full interval table](../results/verdict_intervals.csv)

## What is the strongest comparison?

The original fixed competitors choose retrieval, locator or learned order and buy zero through eight passages. We enlarged this group of 27 by giving every fixed plan the new final answer rule as an additional choice. A third group includes nine fixed counts with the new adaptive choice of the next address. The last nine can respond to observations. The cheapest lottery over each group that preserves the four **sample means** to within one point is certified with exact rational weights and prices. The cost ratio below uses the middle group of 54. The last column also uses those 54 but asks for maximum F1 at the new reader's actual mean number of reads. This is a separate optimization.

| Collection | Primary reads | Minimum with 27 | Minimum with 54 | With adaptive order too | Ratio vs 54 | Primary F1 gain at equal work, points |
|---|---:|---:|---:|---:|---:|---:|
| Original three | 1.694 | 7.387 | 6.461 | 5.313 | 3.81× | +0.815 [0.593, 1.028] |
| SQuAD development | 1.942 | 5.938 | 4.739 | 3.841 | 2.44× | +0.214 [−0.150, 0.606] |
| AdversarialQA | 4.515 | 4.603 | 4.229 | 3.653 | 0.94× | −1.427 [−2.203, −0.797] |

The primary choices passed the four pooled averages in all three rows. One original panel lost 1.78 hard points. With the stronger uncertainty requirement the primary failed in **all three rows**. The one-sided 1% endpoint for change in hard F1 was −3.674 points on the original questions and −4.413 on SQuAD development. On AdversarialQA the limiting endpoint was mean F1 at −1.354 points. The near-one-read primary setting selected for the mean used 0.968 reads, lost 0.950 F1 point overall and lost 30.40 points on hard questions. Selecting for the weakest group at 0.965 reads cost 6.12 points overall.

The [previous source clock](CROSSING.md) retains the stronger quality result on the original three and on SQuAD development. Its read savings against 54 fixed choices are 3.80× and 2.54×. It beats that equal-work lottery by 1.200 [1.006, 1.384] and 0.478 [0.156, 0.768] F1 points. On adversarial questions its advantage disappears. The new fifteen-state reader needed more work there, improving late and hard results while losing 1.02 points of mean F1 to the clock.

On the first 30,000 questions the new rule used 0.0043 fewer reads [−0.0261, 0.0339] but 2.89 more wrapped input tokens [−2.55, 8.57] and lost 0.394 [0.226, 0.557] F1 point relative to the clock. Its planning, callback and answer-selection code took 0.546 seconds in total, versus 0.299 for one step and 0.131 for the earlier clock. These single measurements exclude the shared forecast and the actual inference needed to produce replies. The three neural forecast runs together cost 1.99 seconds. The controller used one CPU thread during a separate GPU study.

We used 10,000 paired article resamples within collection. Brackets are descriptive central 95% intervals. The best competing fixed lottery was selected again inside each draw. These collections were used in earlier experiments. There is no adjustment for the many secondary comparisons. Exact proofs concern the finite menus and supplied grades.

[Independent mixture proofs](../output/verdict-fixed.json) · [Work limits](../results/verdict_limits.csv) · [Active components](../results/verdict_shares.csv) · [Original fixed comparison](../results/verdict_envelope.csv) · [Enlarged comparisons](../results/verdict_expanded.csv) · [Decision criteria](../results/verdict_decision.csv) · [Article totals](../results/verdict_articles.csv.gz)
