# Can we keep the conserved part at every resolution?

[Observed loss of conservation](evidence/BARY.md) · [Derivation of the first step](THEORY.md#623-the-first-step-is-a-positive-redistribution-of-what-was-omitted)

The numerical test gave a precise obstacle. At a fixed end time, a better simulation of the original gradient equation gave a worse match for the total attention mass and weighted content. We can separate the known part of the solution from what remains to be learned. The writer should calculate the total correction directly and only spend computation on redistributing **differences between queries**.

## A proposed repair

Start with the exact one-step distribution. A later update must preserve the weighted sums of all its columns. This is equivalent to making the new step orthogonal to the common mode, the part seen equally by every retained word in the chosen metric. We can preserve those sums while guaranteeing that messages stay in range. For each retained word choose a number between the largest absolute added message coordinate and the added mass. Allow the mass to move above that floor, and each signed message coordinate between the positive and negative floor. This separates mass from content while retaining a feasible starting point. Use a single shared shift per channel before clipping each entry. Find the shift by matching the original total. Recompute the floor between steps or keep it fixed.

## Comparisons

[Characterization of attention compression](https://arxiv.org/abs/2608.21541) separates score concentration, omitted contributions and task loss. [SelKV](https://arxiv.org/abs/2607.16213) also distinguishes merging from compensating for merged mass. The scalar projection is related to [capped simplex projection](https://arxiv.org/abs/1503.01002). The question here is whether exact preservation is compatible with **every intermediate** fit, and how much objective improvement that guarantee leaves available.

For an independent numerical test, reuse the synthetic generators of [the first check](BARY-CHECK.md), with 16 fresh groups starting at seed 174301, all three spreads, four widths per group and power one. Use the same nonnegative probabilities without angular augmentation. Use all 128 calibration rows generated as before, followed by 128 independent scores for the same values. Keep all row weights and totals local to the calibration rows. Compute the test discrepancy from the new scores only.

Use 1, 2, 4, 8 and 16 full updates including the initial redistribution. Compare with unconstrained updates, ordinary cone projection and a direct fit that freezes all mass corrections at the first step. For that last fit and the two additional conservation schemes, solve the shift equations to double precision. Use the midpoint between current content magnitude and current mass for the fixed floor calculated once at the start, and also a moving midpoint. Report retained-mass and message errors jointly, the fraction of calibration error remaining relative to step one, largest conservation defect relative to the total mass added, largest range violation, and root mean squared error in new-query outputs. For an unconstrained method also test for nonpositive denominators. Publish all methods. Reserve a language comparison for a separate experiment if the numerical behavior warrants it.
