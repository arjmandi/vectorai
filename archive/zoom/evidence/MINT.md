# Can we decline an expensive answer after seeing it?

**One selected policy met all four one-point quality averages on both queues at 1,664 calls each.** This is a useful candidate for a live test. The second queue’s count ratio was 1.846×. Matching a 2× reduction requires at most 1,535 calls there, a gap of 129. No reported choice met all four strict targets on either queue. The difficult groups are small and still too uncertain to claim protection.

[Idea](../MINT.md) · [Frozen choices](../MINT-RULES.md) · [Why the scores can be combined](../THEORY.md#984-making-the-final-choice-with-already-purchased-words) · [Previous routing](LYCHEE.md) · [What was possible](FIG.md)

## Two separate tests

Use the original two queues of 2,048 requests on 48 articles each. Every question keeps its real retrieval results. After a purchase the reader can return either its initial compact answer or any paid answer so far. Reconstruct the probabilities of the paid answer and its expected positional overlap from all legal intervals up to 30 wordpieces. Keep question order, purchased locations and cost identical to the earlier routes. The answers alone can change. Try 2,400 return rules under each of four acquisition policies on the first queue. Choose among them there only. Repeat the selected rule at three previously specified larger budgets. All comparisons are exploratory.

The primary used the adapted reader with cross-source word credit. At 1,536 calls it achieved 84.72 and 84.52 F1, with low-locator F1 of 50.04 and 41.18. Neither met the four quality requirements. The choice from the first queue used the **original** full reader, the richer posterior, larger credit for a low-ranked source, peak interval probability, same-source credit and no incumbent bonus (entry 914). Giving comparable texts from other locations credit was not essential.

| Choices and costs | Answer F1 | Source % | Low search F1 | Low locator F1 | F1 vs best equal-count mixture, 95% |
|---|---:|---:|---:|---:|---:|
| First queue, eight reads | 86.65 | 91.85 | 67.13 | 67.20 | — |
| Selected, 1,536 | 86.11 | 92.43 | 84.22 | 66.54 | +3.72 [2.88, 4.18] |
| Selected, 1,664 | 86.29 | 92.33 | 85.47 | 66.54 | +2.94 [2.17, 3.62] |
| Second queue, eight reads | 86.15 | 92.24 | 59.29 | 51.72 | — |
| Selected, 1,536 | 84.91 | 91.94 | 60.00 | 47.62 | +3.23 [2.09, 3.77] |
| Selected, 1,664 | 85.42 | 92.19 | 62.60 | 51.32 | +2.79 [1.72, 3.25] |

The matching mixture may use at most the same number of paid reads on average. Rebuild the assignment and reselect the rival inside each of 10,000 paired article draws. At 1,664 calls the second queue’s advantage over a random reassignment of the same depth counts in expectation was +4.74 [3.93, 5.50]. Shuffling first bids instead gave +3.12 [2.15, 4.08]. The selected result used 1,468 opening calls, 196 additional calls and 580 compact-only answers.

## Why this remains an open result

* **Statistical uncertainty.** The second queue’s low-locator difference against eight reads was −0.39 [−19.82, 15.83] across only 27 questions. On the first it was −0.66 [−12.50, 11.31] across 26. The second queue’s overall F1 difference was −0.72 [−1.72, 0.19]. Passing on averages is weaker than statistical noninferiority. The 1,664 allowance was a prespecified sensitivity setting.
* **Attribution.** At 1,664 calls the new resolution rule changed 50 first-queue answers versus retaining the previous output at the same purchases. The F1 change was +0.32 [−0.07, 0.81]. It changed 41 on the second queue. Nine improved, 15 worsened and F1 moved −0.25 [−0.58, 0.05]. The evidence supports assigning reads by question difficulty more than it supports this particular return rule.
* **A moving cost target.** The 54,516 fixed options gained all 76,800 additional combinations of route, depth and final rule. The 131,316 entries include duplicates. Unique new action vectors counted within each route and depth summed to 65,885 and 64,919. The strict and tolerant minimum costs from the certified mixtures fell to 1.80283 and 1.55876 on the first queue and 1.73435 and **1.49969862** on the second. Its one-point count ratio at 1,536 calls is 1.999598× before the quality check. Rounding hides the miss. At 1,664 calls even a perfect allocation at that same cost cannot reach 2×.
* **What we charged.** Every original full-reader call counts, including those whose reply was discarded. Altering the hidden paid values left every one of 314,572,800 candidate return decisions unchanged across the two queues. Recomputing the 65,536 answer maxima found no illegal selection and 272 independent endpoint calculations differed by at most $3.89\times 10^{-16}$. The compact predictions, retrieval, selection and verification would all require additional service time. These tests establish no wall-clock gain.

[First decisions](../results/mint_tune_scores.csv) · [Second decisions](../results/mint_check_scores.csv) · [First prices](../results/mint_tune_costs.csv) · [Second prices](../results/mint_check_costs.csv) · [First paired differences](../results/mint_tune_paired.csv) · [Second paired differences](../results/mint_check_paired.csv) · [Changed outputs](../results/mint_check_allocation.csv) · [Tests](../tests/test_mint_grade.py)
