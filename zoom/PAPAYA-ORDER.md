# Interrupt a question only when the shared budget is exhausted

[Core](PAPAYA.md) · [Charge comparison](evidence/QUINCE.md) · [Earlier compact forecasts](MANGO.md)

No new answer scores have been computed. The forced first purchase followed by the earlier continuation would require 2,523 calls on the first queue and 2,532 on the second. An independent reproduction matched each previously active path for the original decision. Keep this continuation and its six existing variants on both full readers. Also truncate each at one, two or three calls to test the price of long paths. Include a new fixed family for each reader, premium and terminal adjustment. Enforce each positive depth even if a bid is small, but allow the sequence of locations within that fixed depth to react to all earlier replies. Require exact agreement on every earlier purchased prefix.

## A risk score for the cheap reply

Choose a passage by the highest GATHER field probability or the 0.75 GATHER and 0.25 RESCUE blend. In a separate control use the GATHER single-position probability. Choose its cheap span from the peak MAPLE, peak SUMAC, geometric peak, average-utility, robust-utility and earlier locator alternatives. Keep all three frozen forecast types (equilibrium, single step and direct). These answers already occur in the fixed comparison.

Let $j$ be the selected passage and $U$ its lower expected token overlap under the MAPLE and SUMAC predictions, conditional on that passage. Let $p$ be a vector of source probabilities divided by the greater of one and their sum. For each rank adjustment $w$ define

$$R(p,U,j,w)=\sum_{k\ne j} w_k p_k + w_j p_j(1-U).$$

This is worst-case expected regret relative to a perfect read on any available source under the two postulated span laws, with no possible value for a missing source. It is an estimate. It is not a bound for unmodeled shifts, character scores or human judgments. Test ranking by $1-U$, by $1-p_j$, by the GATHER shortfall prediction at the original locator, by the risk at uniform weights, by the risk with $(u,v)=(2,8)$, by the corresponding maximum over GATHER and RESCUE field probabilities, and by adding the compact source prediction to that maximum. Also test a risk restricted to weighted competition outside the top three in either ranking plus the unweighted span shortfall. In the compact forecast average the same three distributions as the earlier MANGO rule. Sort in decreasing order, with stable ties. For a shuffle comparison permute the request order with seed 910978. No labels or new paid responses enter these ranks.

## Decision rule

The primary serves 0.75 reads on average, uses the 0.75 blend, equilibrium, geometric peak and maximum across the two source forecasts at the earlier premiums. Use the full adapted reader and the original $u=2,v=8,b=2$ continuation without truncation. For each queue budget also select one policy per compact model and an overall policy on the first queue. Minimize the maximum shortfall from the four one-point limits, with zero for satisfying all four. Prefer higher answer F1, then lower total purchases, then enumeration order. Preserve the same selection when scoring the second queue. Keep all failures, including failed transfers or failure of the primary against a selected variant. Show the previous response at the half-read and two-read comparisons when applicable. Distinguish the effect of queue order from the effect of predicting the location of the next passage. Emit scores and schedules for direct comparisons at fixed inputs with the primary. Report both no-loss and tolerance tests against the updated fixed mixture. These remain familiar exploratory panels.
