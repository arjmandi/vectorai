# Can we avoid counting all groups of four?

The [first pivot trial](PIVOT-FIT.md) selected a direct pair method. It did not establish the value of projecting toward full consistency. The next comparison concerns **exactly reproducing the fully consistent ranking**. It cannot retroactively make the projected model win at relevance. Use the already fixed relational classifier, correction gain and odds power 1.5, prefix 128 and predicted count weights on all 1,953 requests. Also evaluate truncated prefixes for scaling. The unnormalized joint-count sum is the target, with sizes below four always paid. Preserve both the 8- and 32-member sets. The question concerns sums of all positive clique masses incident to each fixed vertex. [Clique listing](https://epubs.siam.org/doi/abs/10.1137/0214017) and finding a single heaviest clique solve different tasks.

## 1. Scientific test

For the unprocessed vertices take $A_{ij}=H_{ij}^3$, with $H$ the positive symmetric affinity of the exact four-member law. Each quartet has three perfect matchings. The geometric mean of the three products of $A$ along these matchings is exactly its mass. Their arithmetic mean is a separable upper bound. Summing that bound over quartets incident to a vertex requires only edge sums with the two paired endpoints excluded. A looser bound ignores some of those exclusions. Test against enumeration, including equality cases where affinities factor into individual vertex strengths. Confirm that agreement of reciprocal edges alone is insufficient by measuring errors of the earlier projected gradient solver from 0 to 32 iterations.

## 2. Architectural test

Keep exact completed contributions and positive upper bounds for the residual. Each expansion enumerates just the quartets containing a chosen remaining vertex and removes that vertex. Accumulate all four members on every expansion. Compare several policies including highest bound, first unresolved rival and original rank, with a choice of infrequent checks. If the combined score of each outsider is below the lowest admitted lower endpoint at both requested depths, stop. A policy may fail to separate until every relevant quartet has been paid. Keep the independent direct pair comparison and all model preparation visible.

## 3. Time and accuracy

Choose a schedule on eight development volumes and run a paired interleaved comparison on the final 20. Require exact agreement with dense enumeration at both depths, reporting numerical behavior at ties. Time the dense quartet aggregation alone, the full consistency calculation from cached pair potentials, and a matched direct competitor. Use 5,000 paired block draws. Charge all setups the method needs. The original book and passage extraction upstream of those pair potentials is common, so no ratio here is a full answer-service claim. Report actual combinations visited and the much stronger lower-cost direct scores separately.
