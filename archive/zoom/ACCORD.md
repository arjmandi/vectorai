# Can we afford one full read on average?

[Preceding design](evidence/DIVIDEND.md) · [Limit of skipping proposals](evidence/PLEDGE.md) · [Independent source estimate](evidence/RESCUE.md)

The earlier opening used the same weight for the opportunity at other addresses as for the estimated improvement on the most likely one. A source at another address is useful only if we can find it, choose it and read it correctly. Meanwhile the final choice among purchased passages barely relied on the second source estimate. Try giving these two decisions different roles.

## Question and status

This is an exploratory redesign on familiar panels. Before this test we inspected earlier results on all panels. We also tried several opening weights, prices, limits on depth, rules for retaining a difficult incumbent, raw and relative log odds and ways to vote on 3,072 design questions. The pilot suggested a specific combination. On design it used about 0.946 full reads with −0.57 F1 points overall and +4.40 and +5.62 points on the two difficult groups. We lock it here before evaluating the new decisions on assessment. No new model fitting. No new claim of independent replication.

## One specified intervention

1. Keep the same eight addresses, evidence, models, mixed source probability $p$, first choice $j=\arg\max p$, hybrid improvement forecast $g$ and rank weight $w$ as the earlier primary. Keep $u=2,v=8$ and the paid search including its multiplier 2 on log rank weights and continuation price 0.08838835. Use full precision in the code.
2. Start full reading when
   $$
   \eta \sum_{i\ne j}p_i w_i+p_j w_j g > f.
   $$
   Use $\eta=0.03$ and $f=0.0625$. If the first term suffices, omit the proposal. Otherwise request the equilibrium proposal at $j$, including on a tie. Return that proposal if we buy nothing. The factor 0.03 discounts the uncertain opportunity elsewhere. It is an empirical design choice, not a measured conditional probability.
3. For each purchased answer let $S_i$ be the original unadjusted score including its retrieval prior and answer evidence. Let $q_i$ be the second model's source probability after reading that answer. Its inputs exclude the locator's proposal. Among purchased answers return the largest
   $$
   S_i+3 \log w_i+3\log(q_i/(1-q_i)).
   $$
   Break ties by retrieval order. This second opinion changes **only** the returned answer. It is correlated with the first and with $S_i$. Adding the scores is a decision rule with no presumption of statistical independence.

Compare the previous and new opening weights, opening prices and final scores in a full two-by-two-by-two experiment. Include alternatives varying one factor at a time around the new rule. Before pricing a weaker locator, compare a locator-informed second vote, a lower vote, alternative rank weights and removing the vote. Also compare a higher and lower continuation price. Secondary options remain secondary even if the primary fails. A new measurement of wall time would be needed to price all features, models, batching, retrieval and decoding.

## What must be demonstrated?

Before accessing references, save ordered purchases, proposals and answers for the five assessment panels. Verify the previous primary's receipts. Give fixed-depth competitors the new terminal scores at all eight positive depths and all eight existing rank schedules over the same mixed probability. Include all 5,513 existing entries, including the zero-depth proposal alternatives. Independent mixtures of fixed depths get their best exact full-read requirement subject to the same four observed mean constraints. At equal work, give these mixtures their best overall F1 separately on each resample.

The primary evaluation is the pooled original 30,000 questions. Use the same comparison with reading all eight, four lower first percentiles at least −1 point and the upper 99th percentile at most one full read per question. Quality measures are F1, annotated paragraph hit, F1 on late retrieval and F1 on low locator. Use 10,000 paired article resamples within panels. Also publish all three components, SQuAD development and AdversarialQA. Repeated examinations, few independent difficult cases and shared training sources limit confidence even if a rule clears all five thresholds.

Charge full reads separately from small proposals. Compare counts, price the additional calls at 5% of a full read as before, and compute the break-even price against the earlier methods. Saving full reads alone cannot establish that the system runs faster.
