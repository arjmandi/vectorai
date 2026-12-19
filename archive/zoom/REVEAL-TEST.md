# Can an exact session help a reader?

[Question](REVEAL.md) · [Code](src/reveal.py) · [Held-out controls and signals](FIRST-POLICY.md)

## Data

Use all 454 development and 908 test expert accounts, with only the targets available at the corresponding scales entering the overlap statistics. Check numerical statements on all 908 inputs. The previous graph reader, its simple controls and two conditional generation systems have already been evaluated. These results are follow-ups. The 236 small-case tests and random consistency checks were run before building this account comparison.

## Construction

Interpolate from no evidence, through the tiny and short preferences, to all evidence at four equally spaced knots. At each inner knot use the earlier graph predictor's two-excerpt headline rule and corresponding six-excerpt extension to compute **rewards**, adding a cost per run. Use the independent optimal reward per word at an estimated target length as its price. Normalize the resulting decision scores at each knot by this price, with a positive floor. An additional multiplier changes the relative weight of early decisions. In the actual continuous optimization a separate positive fee discourages opening many excerpts. The solver respects directed cue constraints without replacing them by high floating-point penalties. The controls compare the same rewards, greedy decisions at each knot, a single short objective at both knots, and the original word-capped writer. Tune fees, target amounts and weights on development. Apply the same study to the selected first-position evidence if it becomes available.

Hold the slider and cap promises separately. At a requested level, retain all complete release events up to the first budget violation, including any event that hits the limit exactly. Report the resulting length, clipping, blank and fragmentation rates. Retraction is illegal for the continuous path. Independent decisions and unrestricted previews need not honor that constraint. Report both the maximum predicted utility with arbitrary reselection and the maximum with irrevocability over the whole parameter interval. Neither number is guaranteed to predict word overlap.

## Numerical work

Measure the continuous dynamic program against a native optimized grid recurrence on 1, 2, 4, 8, 32, 128, 512 and 2,048 subintervals per knot interval. Each method computes the full session and recovers all release addresses. Report costs for every resolution even if nearly all the textual value can be attained on a coarse grid. Use an integrated error threshold of $10^{-6}$ **per address**, an additional $10^{-8}$ check, and a separate display disagreement metric. Use random order repeated across independent groups and paired resampling by group. The input is known at every knot. Timing of the solver excludes the same prior modelling, calibration and subsequent display work. Also profile a longer chain and deliberately unusual coefficients. Keep compiler, precision and machine fixed.
