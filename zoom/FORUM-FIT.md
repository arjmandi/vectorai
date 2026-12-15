# Can past changes in evidence scores help predict the next change?

The [second study](FORUM-B.md) is in preparation. No development relevance has been used. Keep the 12 communities separated as in [FORUM](FORUM.md). Match the quality invoice of one ranked collection. Each request receives its first $d$ title reviews in the existing static order, and then $k\le d$ longer inputs in *observed* title-score order. The remaining 32-candidate tail and the list through rank 100 must remain a permutation of the original order outside the changed prefix. A title request and a body request both cost their full input, even if some of their words coincide.

## Scientific proposal

Use the order after title review as the coordinate system. The first coordinate is the strongest candidate for this particular question, however it was found. Seek similar development questions using only title responses and available price and rank information. For donor $j$, let $B_{ji}$ and $T_{ji}$ be full and title responses of its candidate in this order. A provisional response for the current candidate at rank $i$ follows

$$
s_i(0)=T_i,\qquad ds_i/dt=(B_{ji}-T_{ji})[i\le k].
$$

At time $t$ in 0.25, 0.5, 0.75 or 1, use the resulting order and donor relevance labels at corresponding ranks. Allow both the paid-prefix and the interleaved rules. Estimate the improvement in discounted gain over taking the title order. Average over nearest cases, keeping every donor's joint changes together. This gives credit only to moves that cross other candidates at the recipient's actual score gaps. Do not mix the labels of independent positions. The direct matched estimator uses the donor's original score gaps and the same neighbors, labels and outcomes. Compare the price of evaluating the field with this simpler method. A separate ablation can learn a regression of the gain itself. Test exactness with explicit order enumeration, repeated scores and nested budget stress.

## Development choices

Use width 4, 8, 16 or 32. For a queue that cannot afford it, drop to the next smaller width across the whole queue until feasible, falling back to zero. Do not charge a larger width when that decision can be made from available lengths alone. Use the same candidate set and wholesale title purchase for all comparable arms. The subsequent allowed opening counts and combinations are frozen in [B](FORUM-B.md). Include the following families.

1. Direct outcomes and rank transfer with 32 or 128 nearest neighbors. Include an equal average of the two, and a matched rule that ignores all received scores and uses only rank and charge information.
2. Direct ridge and boosted multi-output regression. Include a pooled table constant across queries, which can still exploit individual prices. No free post hoc target-based action assignment.
3. Simple maximum, score percentile and gap schedules. Choose a diminishing logarithmic gain at rising review depth times estimated uncertainty. For these use the best fixed full weight and prefix/merge choice on the fitting communities, selecting it by average gain over affordable positive counts without input from the new community. Allow a saturating exponent of one and four.
4. An unavailable oracle for legal paths using reference labels. Also include all fixed baselines from B. Collapse options with the same charge by keeping the highest predicted gain and then the first action. Jointly allocate the remaining tokens exactly up to the stated fixed-point precision.

Select by mean nDCG@10 across the three held-out community folds at the primary price. Retain the best rank-transfer method, the best direct neural or linear regression, the best simple schedule, the best overall deployable rule and the matched neighbor-only control of the rank-transfer winner. Keep the raw maximum and margin controls. Break ties deterministically. Keep the method names and development scores public in the ledger. Repeat selection separately on the title proposals, with the full-proposal result primary. For the primary comparison the learned candidate competes with the best selected simple method. If the best method overall is simple, disclose that. Include the quarter, three-quarter and full caps for secondary comparisons. Count an exact fallback to a non-review order as zero cross-encoder calls, never as a successful review. Report any programming or execution issue transparently.
