# Can we solve every reading budget in one sweep?

[The shared queue](evidence/QUEUE-LIVE.md) · [A reason to retain context](ROWAN.md) · [The forecast a reader can afford](MAPLE.md)

A document word can be dropped, can inform the first six layers of a reader, or can continue to the final layer as a possible answer. Its two predicted gains $e_i,d_i$ need not be decreasing. A word with little effect on early context could complete the final answer. Keeping that word to the end requires paying both costs.

**Question.** Given a finite list of gains, compute the best total predicted value at **every integer allowance**, including allowances that no uniform price can induce. Count a unit of work as one token crossing a block of layers. Longer questions, padding, the number of attention pairs and front-end costs still affect elapsed time. The solver gets no credit for a speedup of an answer service until such a service is measured.

## Scientific claim

Let $U_i(j)$ be the sum of the first $j$ gains at position $i$. Use $U_i(0)=0$ and $0\le j\le b$. Define
$$
V(k)=\max\left\{\sum_i U_i(j_i)\ \middle|\ \sum_i j_i=k\right\},
\qquad 0\le k\le bn .
$$
Each depth is an integer. A negative gain is legal. A request to spend **at most** $k$ can take the running maximum. We will derive a price field giving the fractional upper bound and a discrete correction for every budget. At two blocks it will also return actual selected layers on request. For fixed $b$, aim for sorting time for the complete curve and linear storage. A value for each budget fits in linear space at fixed depth. Listing every chosen word separately at every budget could require quadratic space.

[Multiple-Choice Knapsack with Small Items](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.29/LIPIcs.ESA.2026.29.html) gives a powerful general proximity approach and a linear-time guarantee at fixed maximum weight range for a **single** capacity. Our question is the whole curve. We make no priority claim. An implementation comparison to ordinary dynamic programming will not establish superiority over the fastest possible single-capacity algorithm.

## Tests specified before use

1. Use integer scores and check exact equality against a separate dynamic program, including ties, negative values, strict reversals, flat parts, fully convex rows and very short arrays. Verify recovery of the individual depths for two blocks. Compare the specialized two-block calculation with the general version. Check every allowance on small cases.
2. Compare the price upper bound, spending the available budget in the order of the price changes, and the integer optimum. Report how often the distinction matters, the worst gap, and a counterexample to the idea that an optimal solution must expand as the budget grows.
3. Scale from hundreds of tokens through **at least one million** positions for the two-block reader with simulated integer gains. Time the entire value curve after loading its coefficients, using matched outputs for direct comparisons. Run an additional multi-block stress test. Avoid a quadratic allocation at the largest sizes. Tiny runs must include setup overhead. Report the first run for the large trials and medians for repeated smaller ones.
4. Only after these checks may the optimizer be used to select positions in a real reader. The model forecasts, answer agreement, correctness on human references and wall times are separate tests. The mathematical guarantee covers additive predicted utility. Interactions between words can violate that assumption.

### Related models

[Learned Token Pruning](https://arxiv.org/abs/2107.00910) learns attention cutoffs. [Token and Head Adaptive Transformers](https://aclanthology.org/2022.coling-1.404/) combines progressively removing tokens and heads with a search over compute profiles. The measurements here keep the attention heads fixed and adapt individual words to a new question. The proposed gains come from **before** the joint read, so they can be less accurate than a decision made after observing several layers.
