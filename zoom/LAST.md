# How many paragraphs do we need to open to keep every level of detail?

**15 December 2026.** The [book comparison](VERTICES-MENU.md) tests separate local and contextual records. Here the reader can refer to **both**. Score a whole novel with a cheap record. Using those addresses, decode the richer record for some paragraphs. A user may first ask for three passages, then eight, then 32. We want to preserve the same choice at each level that an exhaustive fine read would have made. We also want to avoid removing what the user has already seen.

This is a numerical experiment with an independent check against the actual evidence. All the novels have been studied before. Fix the two records from the training work. The coarse reader is the three-byte WordPiece version, without incidence displacements, with gradient shrinkage multiplier 1.5. The fine reader is the 12-byte version with the same multiplier. Use the specified writers even if other settings win the validation contest. Neither record uses validation or test questions in its fit. The full-cost alternative on the same pair recomputes all fine scores. A second target is the original uncompressed pretrained score. This control needs access to a different memory and may not be available in a compact deployment.

## Learn exactly when a stopping rule would have failed

Let $b_j$ be the cheap scores sorted in descending order, breaking ties by address. When the reader opens item $j$, let $f_j$ be its fine score. At depth $m\ge k$ let $T_m(k)$ be the $k$th largest fine score among the open items. Define a common offset $\Delta$ as the median of $f_j-b_j$ on the first three, and a scale $s$ as the population standard deviation of the cheap scores, with a floor of $10^{-12}$. For a fixed number $t$, stop as soon as

$$
\frac{(T_m(k)-b_{m+1})-\Delta}{s}>t
$$

or all paragraphs have been read. Let $r_k$ be the last cheap rank of any of the true first $k$ fine winners. If $r_k=k$, any legal stop succeeds. Otherwise the **smallest safe parameter for this request** is exactly

$$
u_k=\frac{(T_{r_k-1}(k)-b_{r_k})-\Delta}{s}.
$$

Every failure occurs before $r_k$. The stopping statistic can only increase with $m$. Check the last possible failure, even if a particular run would already have stopped. Success at all three cuts is equivalent to $t\ge\max_k u_k$. The unknown winner rank enters only in calibration and evaluation. An actual request never inspects the fine values of unopened candidates.

Two consequences matter for design.

- The reader can expand in one pass. Increasing $k$ can only decrease $T_m(k)$, so a larger request never needs fewer inspections at a common price. A correct early answer also cannot change after expansion. A wrong early answer might. Compare raw displays to a protected display that keeps the earlier list in order and appends the highest-ranked new addresses until the enlarged quota is full.
- We can open several items together without changing even one stopping decision. After $m$ inspections, if we open $j<k$ more, the future $k$th value is at most the present $(k-j)$th value. Use that upper bound to find the first possible stop even with arbitrarily high new scores. All intervening reads are unavoidable. This groups work without predicting the missing scores. Also test a single second batch that freezes $T_k(k)$ at the first possible stop and purchases its entire implied prefix. It can over-read.

## Comparisons and limits

Use the 749 validation questions to calibrate a **single price for all three cuts**. Sort the request maxima and use order statistic $\lceil(n+1)(1-\alpha)\rceil$, using infinity if it exceeds the sample size. Use $\alpha=0.05$ as primary and 0.01 and 0.10 as diagnostics. For exchangeable calibration and new request scores this gives simultaneous marginal success at least $1-\alpha$, by the rank of the new value with random tie-breaking. The books form clusters, the question distribution changes across books and we have observed results for these titles before. **Use empirical transfer results, not this exchangeability theorem, to judge the novels.**

Compare five rules, each calibrated on the same whole-request failure event.

1. For a fixed budget proportional to $k$, use the critical value $r_k/k$ and open the largest prefix whose depth divided by $k$ does not exceed the budget factor, with at least $k$.
2. For a cheap score margin use $b_k$ in place of $T_m(k)$ and zero offset.
3. For the one-extra-batch rule use $T_k(k)$ in place of $T_m(k)$ and the same three-observation offset.
4. For a live rule without offset keep $T_m(k)$ and set $\Delta=0$.
5. The primary live rule uses the displayed equation. The safe parallel batches must agree with the serial policy exactly. Check this by independent evaluation on small problems and every actual trace.

Use the same 1,953 requests as in the book comparison. Test the 95% joint success target on the 12-byte record first. Measure how many items and original token positions are opened, how many batches the safe algorithm needs, how often earlier choices disappear, and exact recovery of the required evidence at eight and 32. Compare the same rules against the original teacher, under a separate calibration. Identify a best-case cost for fixed budgets at the **observed** success of the adaptive rule for each cut, even allowing a randomized mixture selected in hindsight. Compare with the last-winner lower bound for all prefix methods. An ambitious adaptive gain is a factor of two at equal success. This is a work comparison. Billing both records, the question encoder, index construction, common ranking and fresh decoding requires a separate latency study.

Use 20,000 paired resamples of the 19 works, grouping the two overlapping editions. Estimate equal-work joint success, differences in inspected paragraphs at three, eight and 32 versus the fixed-factor rule, differences in evidence completion at eight and 32 versus full fine reading, and differences at eight and 32 for the protected display versus raw live reading. Adjust for these eight primary quantities using Bonferroni. Also report raw question averages, critical prices, depth quantiles and difficult cases. All cutoffs, method choices and program hashes precede the new test comparison.

Prior work includes [two-stage risk control for ranked retrieval](https://ijcai.org/proceedings/2025/1012), [conformal prediction](https://arxiv.org/abs/2107.07511), [adaptive hybrid retrieval](https://arxiv.org/abs/2608.07152) and [certified budgeted fusion](https://arxiv.org/abs/2609.15143). Our calibration asks when an ordered prefix would first have stopped too soon for one of three requests. It gives no deterministic certificate of unseen scores. That is a different question from [certifying a known upper bound](evidence/WATER.md).
