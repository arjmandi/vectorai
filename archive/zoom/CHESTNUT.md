# How much should one attention head trust its stored words?

[Context experiment](ASPEN.md) · [The governing field](THEORY.md#901-the-potential-at-a-live-query-and-the-real-price-of-stored-context)

A live query can consult stored keys and values at the positions we chose to skip. Even an exactly reused value can be wrong for this question. Determine how strongly to trust this source under a specified uncertainty model.

## Information

Let $u$ be the share of the original attention weight that the stored group would receive with the two sets of keys combined directly. We know the means of the live and stored groups under those supplied keys. We must choose one convex blending weight from $u$ and the following error limits alone. The values used in the two current groups have diameter at most $D>0$ in a given norm. The true stored values may differ from the supplied ones by at most $E$. Each unnormalized attention factor of a stored position can be multiplied by a number in $[a,b]$ relative to its observed factor, with $0<a\le b<\infty$. Live keys and values remain exact at this layer. Score uncertainty in an interval becomes multiplicative uncertainty by exponentiation.

Only the stored share, the diameter and those error limits can determine the blending weight. Compare withholding the stored group, direct use of its scores, the geometric center of the factor interval as a common multiplier, and the best robust convex weight. Permit arbitrary finite groups with the same observed share. The interval model does not assert that a real cache makes these particular errors.

## Required checks

Give a sharp worst-case norm loss for any blending weight. Show an attaining example. Find a provably optimal weight for this uncertainty model, including vanishing value uncertainty, a known common score offset, equal live and stored weights and degenerate cases. Separate a query-specific restriction such as fixed tokens from the aggregate information used in the proof. Report both improvements and cases where an inexpensive control is optimal.

Verify the continuous adversary against enumeration of finite groups and an independent one-dimensional optimizer. Test exact corner cases and at least 1,000 seeded mixtures with a broad range of group sizes, distortions and value errors. Vary numerical resolution. State the cost of applying the weight. A local bound at a fixed incoming query offers no automatic quality guarantee after all layers of the actual reader. A separate experiment must test real scores before recommending this change.
