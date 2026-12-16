# Can another passage change the answer?

**The primary reader met the four quality requirements on the original 30,000 questions, SQuAD development and the adversarial set, including the uncertainty checks.** It needed 1.638, 1.950 and 4.363 paid reads on those collections. It passed the quality checks on the hardest collection at a higher cost than a fixed mixture. A secondary setting using lexical counts and order needed only **1.392** reads on the first collection. None passed all the one-read tests.

[Plan](../OVERTAKE.md) · [Derivation](../THEORY.md#683-the-value-of-an-answer-that-has-to-win) · [Initial forecasts](NEARBY.md) · [Rebuild](../REPRODUCE.md#hj-ask-if-a-new-reply-could-win) · [Stronger comparison planned after inspection](../YARDSTICK.md)

## Two ways a new reply can matter

A paragraph is worth paying for if it can supply a good answer and displace the current one. There is also a risk that a weak answer wins by accident. We estimated the first chance from 2,980 training replies at correct addresses and the second from 21,596 replies elsewhere. The reader prices the benefit to the new location and subtracts the risk to the current leader. It can change the order in which it buys the remaining replies. An expensive call already made counts even when the answer is discarded.

This calculation is exact for a single step in a simplified model of source credit. The substitution of observed score distributions for conditional ones is a statistical assumption. In particular a strong score may be more likely for some uninspected locations than others. The [preliminary gate](NEARBY.md) predicts how much the initial quotation could improve before starting. The [two models](../results/overtake_scores.csv) of reply scores then apply the same estimates across all views.

Of 6,660,000 settings on the 3,072 design questions, 654,863 reached the four sample quality limits and 3,739,088 used at most one read. **None did both.** The least expensive qualifying design choice used fixed windows, the time estimate and 1.177 reads. A separate sequential reader reproduced the purchase and return decisions of all 150 selected settings. On each evaluation panel we recorded 178 acquisition and quotation policies, including 138 distinct executions. Repeated settings carry the same charge as their first execution.

[Intervals searched](../results/overtake_sweep.csv) · [Within-group results](../results/overtake_partials.csv) · [Chosen settings](../results/overtake_selection.csv) · [Frozen choices](../output/overtake-settings.json) · [Service records](../results/overtake_service.csv) · [Receipts and reorderings](../results/overtake_actions.csv)

## Protecting hard cases

The primary uses the exponential word field and the estimated shortfall from perfect F1. The design selected premiums of two for a low initial retrieval rank and 32 for a low locator rank. The winner of the paid replies has **no terminal bonus**. We compare it with changes to one rule at a time and with several separately selected competitors.

| Original 30,000 questions | Reads | F1 change | Correct source change | Late F1 change | Hard F1 change | Four lower limits |
|---|---:|---:|---:|---:|---:|---|
| **Primary** | **1.638** | −0.526 | −0.480 | +1.569 | +4.324 | Pass |
| Same settings with fixed windows | 1.663 | −0.532 | −0.510 | +2.229 | +5.489 | Pass |
| Same settings with lexical counts and order | 1.648 | −0.565 | −0.590 | +2.014 | +5.109 | Pass |
| Predict actual repair when opening | 1.582 | −0.726 | −0.477 | +1.569 | +4.324 | Pass |
| Force an initial read | 1.684 | −0.461 | −0.480 | +1.569 | +4.324 | Pass |
| Ignore accidental displacement | 1.794 | +0.051 | +0.187 | +1.656 | +0.873 | Miss |
| Ignore both chances of displacement | 2.184 | +0.066 | +0.230 | +1.726 | +0.569 | Pass |
| Separately selected lexical input, ignore accidental displacement | **1.392** | −0.417 | −0.267 | +2.870 | +3.121 | Pass |
| Separately selected windows, ignore accidental displacement | 1.344 | −0.445 | +0.200 | +2.094 | −0.295 | Miss |
| Lowest qualifying design cost, applied here | 1.159 | −1.075 | −0.220 | +0.916 | −1.959 | Miss |

Changes are percentage points from the same full reader. The primary's one-sided 1% lower endpoints were −0.775, −0.788, −0.604 and +0.897. It also passed the ordinary mean requirements in each of the three collections separately. It declined to read on 1,364 questions, paid once on 22,785 and read all eight on 746. It changed its order on 1,021 questions, but only 322 ended with a different set of addresses from taking the same number in the initial order. Some of the saving could come from **when** it stops even if the order changes very little.

Relative to the matched window method the primary saved 0.0244 [0.0173, 0.0314] reads and changed F1 by +0.006 [−0.097, +0.102] point. With separately optimized prices, windows and lexical counts could both yield cheaper choices. The estimate of accidental displacement also mattered. Including it saved 0.156 [0.138, 0.175] reads at the same prices but lost 0.577 [0.418, 0.742] F1 point. It is a choice about which errors to risk.

## The secondary result and its cost

The lexical reader with the lowest average work among choices passing the four pooled uncertainty screens used premiums two and eight, a final multiplier of 1.5, an opening price of 0.0743 and a continuation price of 0.1051. This was an exploratory choice among many. Its upper 99% endpoint was **1.465 reads**. Its four quality lower endpoints were −0.653, −0.538, +0.328 and −0.135 points. It skipped 2,970 questions, read once on 22,323 and paid for all eight on 610. It changed its order 581 times and the set of purchased addresses on 159 questions. On adversarial questions its correct-source lower endpoint was −1.390, below the required −1.

| Collection | Minimum fixed work at four means | Primary work | Primary F1 gain at equal work | Lexical work | Lexical F1 gain at equal work |
|---|---:|---:|---:|---:|---:|
| Original three pooled | 5.037 | 1.638 | +0.975 [0.756, 1.176] | 1.392 | +1.624 [1.419, 1.831] |
| SQuAD development | 3.555 | 1.950 | +0.120 [−0.231, 0.501] | 1.654 | +0.205 [−0.211, 0.588] |
| AdversarialQA | 1.346 | 4.363 | −0.509 [−1.226, 0.015] | 3.896 | −1.118 [−1.795, −0.602] |

These are 108 fixed entries before deduplication. The two new groups coincide since the primary multiplier is zero. On adversarial questions the best qualifying mixture can spend 65.38% of the time on one passage and the rest on two. The initial order of the secondary method is missing from this menu. That is why the [next comparison](../YARDSTICK.md) includes all the orders and multipliers we tried. The table compares replayed work. It provides no evidence of a particular wall-time ratio.

The equal-work columns use two-sided 95% resampling of articles, optimizing the competitor again on each draw. These intervals are descriptive. All collections are familiar. There is no adjustment for selecting among the secondary choices.

[All summaries](../results/overtake_summary.csv) · [Depth counts](../results/overtake_counts.csv) · [Decision checks](../results/overtake_decision.csv) · [Uncertainty](../results/overtake_intervals.csv) · [Primary minus alternatives](../results/overtake_paired.csv) · [Paired article sums](../results/overtake_articles.csv.gz) · [Exact costs](../results/overtake_limits.csv) · [Mixtures](../results/overtake_shares.csv) · [Certificates](../output/overtake-fixed.json) · [Earlier 27 choices](../results/overtake_envelope.csv) · [90 and 108 choices](../results/overtake_expanded.csv)
