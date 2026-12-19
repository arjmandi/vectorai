# Can we save first calls by recognizing stable answers?

**Agreement gave almost no additional benefit.** At 1,535 calls on 2,048 requests the selected reader cannot afford even one more call on the second queue under the tolerant price. The primary led the equal-count mixture by +3.17 [2.18, 3.76] F1, but fell short on overall and hard cases. Of 81 reported rows at that allowance, 63 passed all four one-point means on the first queue, zero on the second. None of the 33 rows at smaller allowances passed on the second. No reported row passed all four strict targets on either queue.

[Idea](../NECTARINE.md) · [Frozen grid](../NECTARINE-RULES.md) · [Correction](../NECTARINE-COUNTS.md) · [Proof and counterexample, §988](../THEORY.md#988-what-is-the-greatest-disagreement-two-proposed-answers-could-have) · [Earlier passing allowance](MINT.md)

## Two different claims about similar words

For each candidate, two cheap forecasts and an independent locator can return words. We ask how far the normalized F1s of two such replies could differ for **any** correct answer. This is a question we can settle without the reference. The initial proposed equality failed for repeated words. A new exact recurrence matched all 4,096 pairs of three-word multisets with up to three copies per word, including against every such reference. Additional checks included up to 49 extra uncredited words. The correction tightened 535 and 696 of 49,152 comparisons in the two primary signal tables.

We cannot deduce from this calculation that any compact answer is right. On the second queue, 1,076 of 2,048 leading answers had zero possible F1 disagreement with all three local proposals. We changed how strongly this remaining uncertainty justified making the first purchase. No subsequent offers, local choices or allowed addresses changed. All first offers were computed and verified before loading any paid response, with the original acquisition recreated at the default setting. We tried 15,264 combinations on the first queue only. Some combinations produce identical decisions.

## A point at which the twofold comparison is possible

The 131,316 fixed competitors retained the [earlier bills](../results/mint_check_costs.csv) after repricing. The cheapest one-point mixture on the second queue used 1.49969862 reads per request. At 1,535 charges this leaves a **potential** count ratio of 2.00090×. The table shows why the ratio is unavailable at the required quality. Both groups have 48 articles. All values in the quality columns are percentages or points out of 100.

| Queue and policy | Calls | Answer F1 | Source | Low search F1 | Low locator F1 |
|---|---:|---:|---:|---:|---:|
| First, eight per request | 16,384 | 86.65 | 91.85 | 67.13 | 67.20 |
| First, primary | 1,535 | 86.02 | 92.38 | 84.22 | 66.54 |
| First, selected for one point | 1,535 | 86.35 | 92.43 | 82.97 | 66.54 |
| First, selected for zero loss | 1,535 | 86.00 | 92.53 | 86.37 | 70.38 |
| Second, eight per request | 16,384 | 86.15 | 92.24 | 59.29 | 51.72 |
| Second, primary | 1,535 | 84.84 | 91.85 | 60.00 | 47.62 |
| Second, selected for one point | 1,535 | 84.73 | 91.70 | 57.25 | 37.70 |
| Second, selected for zero loss | 1,535 | 84.63 | 92.09 | 62.76 | 51.32 |
| Second, primary sensitivity | 1,664 | 85.42 | 92.19 | 62.60 | 51.32 |

At 1,535 calls the primary spent 1,369 on first visits and 166 on repeat visits on the second queue. Selection for one point reduced those repeat visits to 107. Selection for strict quality raised them to 289. The latter protected the hard averages within one point while missing overall F1 by another 0.52 points. Relative to the earlier bids at the same allowance the primary moved −0.08 [−0.18, 0.26] in F1. The advantage over a uniform reassignment of the same counts in expectation was +4.86 [4.20, 5.71]. Against eight reads the overall gap was −1.31 [−2.32, −0.11] and the low-locator gap −4.10 [−21.57, 13.20] across 27 such cases. At 1,664 calls F1 relative to the old offer moved −0.006 [−0.114, 0.121]. A better hand-tuned disagreement penalty has little support here.

All estimates use the same local queues, with 10,000 paired article resamples. Each new queue gets the integer part of the advertised fraction times its request count. Rebuild allocations and fixed competition within each draw. These are exploratory counts. Writing, retrieval, computing all forecasts, allocation and delivery still have to be timed. No live speed claim.

[First signals](../results/nectarine_tune_signals.csv) · [Second signals](../results/nectarine_check_signals.csv) · [First quality](../results/nectarine_tune_scores.csv) · [Second quality](../results/nectarine_check_scores.csv) · [First intervals](../results/nectarine_tune_paired.csv) · [Second intervals](../results/nectarine_check_paired.csv) · [Second purchases](../results/nectarine_check_allocation.csv) · [Exact tests](../tests/test_nectarine.py)
