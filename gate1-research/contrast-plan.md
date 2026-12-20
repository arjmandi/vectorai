# How many alternatives should receive measurements?

The [two-alternative experiment](sketch-axes.md) missed 211 true directions among 1,280 measured sites. Was the problem the number of bits or the choice of pairs? This diagnostic changes the shortlist. It uses no source information to choose where to spend the bits. The grader checks membership, giving an optimistic limit on a restricted family of readers. No one receives credit for recovering these words yet.

[Algorithm](contrast_plan.py) · [Proof checks by enumeration](test_contrast_plan.py) · [Per-record observations](contrast-ceiling.json) · [Totals](contrast-ceiling.csv) · [Paired uncertainty](contrast-ceiling-checks.csv)

Condition on a paid 440-byte prefix. Suppose position $i$ has a fixed budget of $b_i$ extra binary measurements, scheduled using only that prefix. The prediction at $i$ can inspect the prefix and those bits only. At most $2^{b_i}$ outputs are possible there. Under conditional probabilities $p_{ia}$, success is bounded by the sum of the $2^{b_i}$ largest masses. The argument counts the output alphabet. Randomization independent of the source cannot improve this expectation. A reader allowed to use bits assigned elsewhere is outside this bound. A learned model's predicted probabilities need not equal true conditional probabilities.

For a fixed posterior use those top alternatives, with $b_i=0$ keeping just the leader. Write $V_i(b)$ for their total mass rounded to multiples of $2^{-20}$. The exact recurrence for the rounded objective is
$$
F_i(c)=\max_{0\le b\le\min(c,d)}\big[F_{i-1}(c-b)+V_i(b)\big],
$$
with $F_0(0)=0$ and all other initial budgets infeasible. Each allocation uniquely decomposes into the final site and its prefix. Backtrack for a total of 64 bits and maximum depth $d$. Rounding can sacrifice at most $n2^{-20}$ expected hits against the unrounded optimal allocation, by applying the half-unit bound to the two sums. At depth one this is runner-up ranking up to rounding. At depth two the second bit can be more valuable than the first, so a greedy algorithm can fail.

| Maximum bits at one site | Field shortlist coverage / 6,400 | Best direct, one update | Paired difference, points | Both fragments covered, field vs direct |
|---:|---:|---:|---:|---:|
| 1 | 5,915 | 5,946 | −0.484 [−1.359, 0.094] | 18 vs 19 of 20 |
| 2 | 5,945 | 5,980 | −0.547 [−1.156, 0.031] | 18 vs 20 of 20 |
| 3 | 5,939 | 5,976 | −0.578 [−1.250, 0.094] | 18 vs 20 of 20 |

The [audit](contrast_ceiling.py) uses 10,000 paired resamples of the five seen source quartets, seed 16241, reselecting between the local posterior and a single update. No simultaneous win in three tests. The one-update two-bit design allocates one bit 866 times, two bits 207 times and zero bits at 5,327 positions. Only 42 measured sites lack the correct alternative. One failure at position 110 offers a quotation mark or closing parenthesis when a closing parenthesis with comma is required. Another 378 unmeasured positions fail. The next check is whether real projections of the target states realize the apparent coverage. This is a new development design and has no access to the reserved split.
