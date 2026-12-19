# Can we rule out a passage by reading one number per word?

[Compact passage record](evidence/WIDTHS.md) · [Larger test](SHELVES.md) · [Earlier certification problem](HARMONIC.md)

**15 December.** In the first four books the selected compact scoring function met the point targets for address overlap and numerical error. The sixteen larger books are being processed. We do not yet have their scores. This test asks how much of a **fixed** passage score can be avoided when reading eight results. We will not change a book's stored coefficients, vocabulary or rule in the course of this comparison.

## A bound that follows the original score

For one question let $w_i>0$ sum to one over its token positions. For a passage $g$ of length $n_g$, consider its finite-strength match

$$
s_g=a_g+\frac{\lambda_g}{t}
\sum_i w_i\log\left(\frac1{n_g}\sum_{j\in g}\exp(t u_i^\top m_j)\right).
$$

The term $a_g$ applies the stored bias and the projected linear correction once. The stored multiplier $\lambda_g$ is nonnegative. The strength here is $t=\sqrt{384}/2$. Repeated word types share a single vector $m_j$. Score the distinct vocabulary once per question position. Subtract any real constant $d_i$ from every logit in row $i$. Add $\sum_i w_i d_i$ back inside the outer sum. Write $K_{iv}=\exp(t u_i^\top m_v-d_i)$ and $x_{ig}$ for the average of these positive entries over the words in the passage.

Compute $h_v=\sum_i w_i K_{iv}$ once for each *type* $v$. A single traversal of a bag of words or its frequencies gives $T_g=\sum_i w_i x_{ig}$. With this one scalar, the largest possible weighted sum of logs is $\log T_g$. Equality requires all the $x_{ig}$ to coincide. This upper bound can be much too high. It treats a very good match to only one word as if the match could be divided evenly among all question words.

Now keep a sparse list of especially strong word pairs. Each pair visits only the passages containing its source word. For direction $i$ and selected type set $J_i$, record a partial contribution

$$
S_{ig} = \sum_{v\in J_i}\frac{n_{gv}}{n_g}K_{iv}\le x_{ig}.
$$

This rules out some even splits. Choose the most favorable allocation still possible, with the same weighted total and the known lower bounds. The optimum is

$$
x^*_{ig}=\max(S_{ig},c_g), \qquad
\sum_i w_i\max(S_{ig},c_g)=T_g .
$$

This is ordinary water filling. The expression is continuous, nondecreasing and unbounded above in $c_g$. When the total equals the sum of the floors, use the floors. Otherwise the positive solution is unique. For any feasible allocation, concavity gives

$$
\sum_i w_i(\log x_{ig}-\log x^*_{ig})
\le \sum_i w_i(x_{ig}-x^*_{ig})/x^*_{ig}\le 0.
$$

For the second inequality, replace every denominator by $c_g$. Terms at a strictly higher floor have nonnegative numerators, so this substitution can only increase their contribution. The resulting sum vanishes by conservation. The special case with no free mass follows directly. Thus this is **the tightest bound available from just the total and those floors**. Adding floors for more pairs cannot weaken it. A useful implementation sorts only the positive floors of a passage and removes each forced mass while the next floor exceeds the remaining weighted average. There is no need to evaluate the logarithm of every residual word.

After adding back the constants and multiplying by the nonnegative coefficient, we have an upper bound $U_g$ on the real score. Process the largest $U_g$ first. Stop when every unevaluated bound lies strictly below the current eighth score. Evaluate ties and use the smallest address for deterministic ordering. In exact arithmetic the result then equals the full top eight. Moreover all and only the candidates with bounds at least the *final* eighth score must be visited in this descending order. An earlier eighth threshold cannot exceed the final one. Once all of these candidates have been visited all true winners have also been visited. This identity lets an exhaustive audit measure the cost of the same search while checking every omission.

## Tests before measuring speed

Use all 406 known questions on the four earlier books and the selected compact packets of [the width experiment](WIDTHS.md). A second arm uses only normalized table responses for question words. These are two different reference rankings. The four books already contributed results. This is diagnostic work on an algorithm. No answer label is needed. The evaluation for one query must not use the next query.

Compare three directions of normalization. Subtract zero, the mean logit over all source positions, or the log of mean exponential weight over all source positions. Collect the largest 0, 1, 4, 16, 64 or 256 distinct table matches per position. Compute floors by traversing the corresponding postings of distinct paragraph addresses with integer word counts. Use position order for ties on the score and table code order for ties in the matched types. Verify every bound against all full scores, including the zero-posting case. At a fixed normalization require monotone tightening up to a declared numerical allowance of $10^{-9}$ in the final score. Add that same allowance to the upper bound before dropping any candidate. Reject and diagnose any violation. Compare the direct ranking against the original deployed reader separately. This establishes empirical agreement in floating arithmetic. A formal proof for an actual implementation requires directed bounds or a second exact check.

For each query count one full corpus traversal of distinct word and paragraph pairs, plus the number of postings spent on floors, plus the full number of question positions times the number of word and paragraph pairs in surviving candidates. Compare with reading every pair for every question position. Also report the direct vocabulary products separately, the sentences or paragraphs left, and the score loss from keeping just the eight highest upper bounds without verification. A relative workload above one is possible. This idealized count excludes lookup formation, sorting, arithmetic, input projections, memory movement, indexing, compaction and setup. Do not equate this comparison with a latency figure. For each query representation choose the option with the fewest total counted interactions on the four books, with deterministic identifier ties. A separate evaluation on the larger titles and a service measurement will be needed. The targets are zero changed answers against the corresponding compact operation and half the work of the direct read. Also disclose the result if all word-to-query dot products are included.

## What is related?

[WARP](https://arxiv.org/abs/2501.17788) accelerates late interaction, [Col-Bandit](https://arxiv.org/abs/2602.02827) uses statistical bounds on partially observed MaxSim and [SiftMax](https://arxiv.org/abs/2612.00706) refines bounds from quantized tokens. [The abc index](https://arxiv.org/abs/2611.28555) is an exact retrieval design for sparse lexical representations. Our test exploits a log of a positive sum and a nonnegative correction. It compares with evaluating that same function directly. It cannot certify that the retrieved evidence is correct or claim a speed lead over those different engines.
