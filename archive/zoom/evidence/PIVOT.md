# Can one passage predict its missing companions?

**Nine more four-passage questions were complete, with substantial uncertainty.** Starting with one candidate and forecasting its companions moved recovery at 32 from 46 to 55 of 480. Across all questions, the same method reduced complete recovery by four. A separate exact algorithm cut the cost of the hardest combinatorial calculation by **10.68×**. It reproduces a more expensive model that has yet to justify its cost.

[Background and decision](../PIVOT.md) · [Frozen choices](../PIVOT-FIT.md) · [Proofs §§171–173](../THEORY.md#171-conditional-distributions-of-a-set-of-supporting-paragraphs) · [Source model](../src/pivot_terms.py)

## 1. Predict a conditional relationship

For this test the reader already knows the book. Each method starts with the same 512 source candidates from the [fragment study](FRAGMENTS.md), ranked by a simpler reader. Treat a paragraph in the first 128 as a possible supporting fact. Its forecast asks which of the other 127 would be needed if this one were correct. At training time the 16 earlier books supply 431,419 directed pairs including 5,152 positives. At serving time the proposed starting point can be wrong.

An ideal set law should give consistent answers when any of its members is used as the starting point. We compared direct aggregation, projection to match reciprocal **pair** probabilities and a full set projection. The latter assigns the geometric mean of the possible rooted masses to each set. An elementary symmetric polynomial gives the conditional normalization. The final marginal can be written as a sum over products of edge affinities in complete subgraphs.

The development objective selected direct pair accumulation with a gain and power of 1.5. We charged 1,953 requests. The primary evidence panel consists of 1,861 requests in 19 books. These books have been used in earlier experiments. The table shows complete recovery with the unmodified rank, development choice and otherwise matched projection. The percentages in the last column use only the four-passage questions.

| Method | 8 passages | 32 passages | 1,024 words | Locked 1,024 | All four at 32 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 37.24% | 49.76% | 37.72% | 37.51% | 9.58% |
| Selected direct pair | 36.70% | 49.54% | 37.61% | 36.81% | 11.46% |
| Full joint projection | 37.78% | 50.03% | 38.53% | 37.99% | 10.42% |

The selected method's gain on four-passage questions was +1.88 points [−0.20, +3.98] and the overall difference at 32 was −0.21 [−1.46, +0.98]. Mean coverage fell from 75.31% to 74.57%. The true candidate ceiling matters. Only 149 of 480 four-passage questions had all four addresses in the first 128, and 318 in the entire pool of 512. The 128-address method cannot bring an absent item into the top 32.

Even supplying a marked starting item gives an inconclusive result on the four-passage subset. At 32 the conditional reader achieved 14.27% compared with 12.92% for the independent one, +1.35 points [−0.53, +3.18]. We averaged over supplied starts without choosing the most favorable one. The primary supplied panel includes the 1,851 requests with an available pivot. At eight the advantage there was +0.41 [0.02, 0.83]. A correct starting paragraph is meaningful extra information and cannot be granted in a live comparison.

[Choices](../output/pivot/policy.json) · [All panels and cutoffs](../results/pivot_test.csv) · [Paired title differences](../results/pivot_test_diff.csv)

## 2. Solving an easier consistency equation has a limit

The pair-balancing algorithm follows a decreasing objective. This is a different target from matching a whole set of four. For the latter, average normalized edge imbalance fell from 0.3413 to 0.00330 after 32 rounds. Average total variation of the resulting marginal relative to the exact projection only fell from 0.0454 to 0.0225. Top-32 membership still disagreed on 1,450 of the 1,953 requests. At size two, two rounds left zero disagreements. In the actual mixed-count comparison against joint projection, disagreement fell from 1,738 to 1,030. Making the easier calculation more precise cannot enforce all the missing higher-order relationships.

[Convergence, marginal errors and changes](../results/pivot_dynamics.csv) · [Diagnostic code](../experiments/pivot_dynamics.py)

## 3. Exact decisions without enumerating every group

The [follow-up](../PIVOT-BOUND.md) keeps the joint projection and asks only for its top-8 and top-32 **sets**. Each quartet has three ways to form two disjoint pairs. The geometric mean of their cubed affinity products equals the quartet's mass. The arithmetic mean is an upper bound and can be added over all remaining quartets using only row and edge sums. When one member is expanded, score all remaining quartets containing it exactly, credit all four members, then remove that member. Stop when every possible outsider is below the admission threshold at both depths.

The development trial chose original rank order with the inexpensive bound, checking after every member. The blind timing test uses the same 1,953 predicted arrays. A common measured cost builds sizes one to three and the quartet affinities. Interleaved measurements vary the quartet calculation. All three expansion policies reproduced every membership at all three widths. There were no fallbacks at 128.

| Prefix | Selected method's speed for the quartet sum | Including lower orders and preparation from pair arrays |
|---:|---:|---:|
| 32 | 4.38× [3.41, 5.45] | 1.38× [1.33, 1.45] |
| 64 | 6.14× [5.59, 6.71] | 1.98× [1.93, 2.03] |
| 128 | **10.68× [9.83, 11.65]** | **3.96× [3.80, 4.11]** |

At 128, the dense method visited 20,834,604,000 groups. The chosen policy visited 1,635,939,197, or 7.85%. Its sum took 1.26 seconds versus 13.45, and the complete calculation from the directed arrays took 4.12 versus 16.31. An alternative expanding the largest bound used 6.83% and 1.14 seconds. This is a secondary result.

**The cheaper competitor matters.** Direct pair ranking from the same arrays took 0.414 s. It changed 1,936 of the 1,953 top-32 decisions relative to the joint projection. It also had the stronger point estimate on four-passage recovery. All these timings exclude the upstream candidate and conditional models. In a separate forecast run, constructing shared features alone took 60.14 seconds and the selected link predictions 45.34 seconds. Accelerating the sum cannot remove that expense. The [first-support design](ORIGIN.md) addresses that earlier bottleneck.

[Proofs §§183–184](../THEORY.md#183-an-upper-bound-from-the-three-perfect-matchings-of-a-quartet) · [Expansion and parity counts](../results/quartet_test.csv) · [Matched ratios](../results/quartet_test_ratio.csv) · [Upstream timings](../results/pivot_cost_test.csv) · [Reproduction AL](../REPRODUCE.md)
