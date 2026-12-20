# Can protection inside the equation help a different row?

**Development test only.** In the [earlier interventions](counter-messages.md) two pieces that uniquely matched the paid signs were reversed by contextual evidence. This suggests two possible mechanisms. The wrong word might reflect only the last choice at that position. Alternatively an error during evolution could bias messages to another position, even one whose own measurements are ambiguous. A post-processing correction suffices for the first mechanism. An improvement on *unprotected* positions is necessary evidence for the second.

## A protected set determined by the record

Let the decoded local scores be $\ell+\log p^0$. The observations $\ell$ come from the packet and $p^0$ is the public prior. At a row with at least two valid candidates protect the strict local winner $a$ only when **exactly one** nominal direction matches every observed sign, and it is $a$. Also require that the implemented local probability for $a$ is strictly greater than all other valid probabilities. All other rows are free. The classifier sees no text, targets, questions or edit locations. The signs were obtained from a continuous inverse, so a unique nominal match need not be the true piece. Report every false protection.

Write $\delta_b$ for the local log score of $a$ minus that of $b$. For the original [coupled map](relation_law.py), write $d_b(q)$ for the additional score difference due to the other rows' counts and the attention message. The unmodified target has log odds $\delta_b+d_b(q)$. The protected target changes only competitors' scores at protected rows. Relative to the original target score of $a$, set each competitor's log odds to

$$
\log \frac{F_b(q)}{F_a(q)}
= -\max\{\tfrac12\delta_b,\ \delta_b+d_b(q)\}.
$$

Apply a masked softmax to obtain all probabilities. This changes neither the set of paid observations nor the public model. At unprotected rows use the original map. Recompute the map from the evolving probabilities every time the derivative is evaluated. Normalize over valid candidates only.

## What is guaranteed

For fixed bytes, on a protected row, $F_a(q)\geq e^{\delta_b/2}F_b(q)$ for every valid $b$. This is a linear inequality in the **probabilities** after the exponent is fixed. It holds at depth zero too. For $\dot q=F(q)-q$, variation of constants gives

$$
q(t)=e^{-t}q(0)+\int_0^t e^{s-t}F(q(s))\,ds.
$$

The weights are nonnegative and total one. Consequently the same inequalities hold at all depths and the winning direction cannot change. The map is locally Lipschitz on the product of simplices. Assume finite coefficients, at least two rows and at least one valid candidate per row. The graph and masks are fixed, the count argument to the logarithm has a positive floor, and every attention softmax has at least one unmasked term. The [evaluation network](relation_attention.py) uses affine maps, matrix products, softmax and tanh with dropout disabled. A finite maximum of Lipschitz functions is Lipschitz. The integral keeps the solution in the compact domain. This gives existence and uniqueness on every finite interval for this fixed packet. It says nothing about whether its winner is correct.

The usual four-stage RK4 step also preserves these inequalities **at step endpoints** for $0<h\leq1$. For $T_i$ the four target values at its stages, expanding the update gives the input weight $1-h+h^2/2-h^3/6+h^4/24$ and the four target weights

$$
\frac h6\left(1-h+\frac{h^2}2-\frac{h^3}4,\quad
2-h+\frac{h^2}2,\quad 2-h,\quad 1\right).
$$

All five are nonnegative in this range and sum to one. Intermediate states need not be convex combinations. The implemented count clamp and log floor define each target off the simplex as well. Test these step identities separately and count any loss of the inequalities under floating point evaluation. The same convexity argument applies to the matched direct updates. Protection alone gives the field no exclusive advantage.

## Test specified before measuring the new map

Start on the same first date pair and then use the seven previously seen pairs at 704 and 768 bytes per version. Fix each of the four original schedules in turn, with independent measurements in each version. The acquisition screen must agree with the four global equivalents from the [regional experiment](zones.md). Use hard first choices for this diagnosis. Each law and intervention has a fixed identity across the test or can be specified by one of the unused method codes in the existing header. Do not select any of them with the grader.

1. Compare the original with application of the constraint at every target evaluation. Compare a cheaper terminal correction that restores the local winner only at protected rows. This latter operation cannot change an unprotected row. Compare a second control using the original local distribution throughout on protected rows, leaving free rows coupled.
2. Apply the same intervention to a single update, four full updates, eight fractional updates, sixteen fractional updates, a frozen derivative target with exact exponential mixing and the field. Measure first-choice errors, lost and gained correct pieces, paired dates, and changes away from the protected positions. Show counts separately for each schedule and rate. Report source-grouped paired intervals as descriptive on these seen data. Keep opposing signs and ties visible.
3. If matching the last decision gives the same gains, credit the correction. If there are changes on other rows but the strongest eligible direct method matches the gains, credit the information flow only. An improvement confined to an endpoint or a hand-selected example is insufficient. A favorable mechanism would still require new independent state-only fits, the state codecs, complete isolated answer reads and a fresh registered population. No solver claim follows from this test.
