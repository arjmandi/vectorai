# Does refinement improve the words that are shown?

[Field and encoding](GROVE.md) · [Earlier archive](evidence/POOL-VIEWS.md)

Use the original 32 candidates and their fixed contextual reader observations for passage-first Bekko. The high-precision reference at every resolution is stored in binary16. At eight cells, the residual planes are relative to the already available direction for the local region, which includes context outside its core. The direct sign control uses a zero initial vector. The stored scales are binary16. The sum of signed corrections is used as it stands. Do not normalize the result again.

Fit the following nine systems on 24 training books. Reuse the earlier two location targets and the phrase boundary targets with the identical training loss, number of rounds and stopping rules. Never train a decoder on a test or validation book.

| Keys | Content |
|---|---|
| `one`, `two`, `four`, `eight` | Exact directions over the requested partition of the core |
| `sign` | First plane relative to zero, eight cells |
| `plus`, `double`, `fine` | First one, two or four residual planes, eight cells |
| `shuffled` | Permute eight full-precision values into the order 3, 7, 1, 6, 0, 4, 2, 5, counting from zero |

Hold the eight-cell decoder fixed for four further uses. `transfer` supplies the first residual plane. `level1`, `level2` and `level4` supply the corresponding exact spatial partitions. For these latter experiments also report unchanged control settings to compare resolution alone. Changing the fitted trees, precision or decision thresholds would obscure the effect. The shuffled control preserves the multiset of scores within a region. It can relearn the distribution of its distorted coordinates but lacks the ordered values as separate features.

From the pooled and token projections, expose score means, maximum, concentration, distance between the local average and the largest value, and the difference from the first proposal. Give a phrase predictor access to the accumulated density at the endpoints, its mean on that interval, center of mass and strongest detail. Half of the probability comes from the pooled direction and half from the mean of the per-token distributions. The new features can depend on the paid answer position only after the observation is received. Every probability density integrates to one inside the region.

Apply all 339 schedules per representation on the 16 validation books. Use the same priority and quality threshold as before, 700 hits across 1,440 views. The primary method is the least expensive passing schedule within `plus`. Record the same fallback, all family choices and an unrestricted alternative before computing the test views. The fixed set comprises 560 previous methods and 429 new controls (13 × 33). Use paired resampling by book with seed 201240. For the primary claim require a quality loss no larger than one point at the lower confidence limit against the earlier exhaustive reader and the strongest fixed count, a ratio of at least two at the lower limit against the strongest mixture reaching both floors, and a strictly positive lower bound on gain at the same input price. Show gains and losses at every width. For the position comparison use the same zero reads, the previously selected Bekko rule and the full 32 observations. Count the cost of each neural reader pair even if its output was already available to the experiment. No active service claim is implied by these recorded outcomes.
