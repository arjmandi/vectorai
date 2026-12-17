# Can we attain the minimum number of input values?

[Earlier local experiment](STRIDE-TEST.md) · [Reflected solution](THEORY.md#706-the-precise-price-of-unexplored-positions)

The symmetric-window limit tells us how far a fast reader should look. It leaves two questions open. Could a less obvious set of probes do better? Can the mathematical optimum actually be attained after accounting for the rounding of the arithmetic?

## A sharper statement

Take $n$ finite, homogeneous positive masses and edges as in modes 2 and 3 of the local test. Knowing $n$, the coefficients, the requested site and the tolerance costs no anchor observations. The anchor at an address is unknown until queried. Apart from its range $[-1,1]$ assume no values, shared prior, correlations, statistics or block summaries. Require absolute error bounded for **every** completion consistent with the observations. No probabilistic exception is allowed. Minimize the number of distinct anchors observed. The simulated oracle happens to return dyadic numbers from an indexed generator. Only the oracle is to use this rule. The information bound would be inapplicable to a reader that knew that generator.

An optimal set for a given count takes the largest response weights. They are unimodal along this path. This makes the problem one of placing a contiguous interval whose two end weights are larger than the first omitted weights on the opposite sides. Test the exchange conditions for both the certified interval and the best interval with one fewer value. In a preliminary calculation at the middle site the two one-sided minima differed by a single observation for the most difficult case. Use exact arithmetic enclosures to settle feasibility.

## Follow-up test

1. Reuse all 64 probe sites, both conductances, the path of length $2^{50}+1$ and the same four tolerances. Output every individual radius and count. Build windows from the coefficients alone. Reject unresolved weight comparisons. Check the optimization against independent small rational systems and every subset for small enough lengths.
2. Keep the true finite-path reflected weights. Visit each selected anchor once. Use fixed-point lower approximations at scale $2^{96}$ and a separate upper bound for roundoff. No floating-point tolerance participates in an exchange proof. Test the actual binary64 midpoint against the exact interval. Report separately whether an exact rational midpoint is adequate. Preserve failures and do not silently extend the window.
3. For each mode, probe and tolerance, also intersect this new enclosure with the earlier reflected and local enclosures. Time planning and reading separately, including output checking and rational conversions in the reading measurement. Compare the number of visits with the first passing reflected setting in the earlier grid. Its repeated visits and its number of distinct sites have different meanings. Neither method is an all-path traversal.
4. This is a refinement after seeing the earlier numerical outcomes. It is a claim for a particular scalar linear problem. It gives no oracle for which words in a novel suffice to recover its meaning.
