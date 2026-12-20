# Can earlier measurements make later ones cheaper?

**Yes on these five development sources. A single conditional update saved more than integrating the field.** These first numbers measure ideal binary lengths for the same target path. The finite packet test is separate.

[Earlier measured result](sign-results.md) · [Equation](sign_refresh.py) · [Causal pricing](sign_forecast.py) · [Prices by block](sign-forecast.json) · [Totals](sign-forecast.csv) · [Paired limits](sign-forecast-comparisons.csv) · [Tests](test_sign_refresh.py)

## What changes during the read?

Both ends know only the shared network, the header, the ordered paid regions and the signs received so far. Let $L$ be the site-wise sum of log likelihoods from those signs. Let $z$ contain a centered log prior per site and per directed edge joining distinct sites of one region. Begin with the centered log of the public prior $p_0$. Use the source site's $L$ for each of its outgoing edges. Over the next unit of internal depth keep $L$ fixed and evolve

$$
q=\operatorname{softmax}(z+L),\qquad
\dot z=P\{\log(4p_0+C(q)) + 0.7 A(q)\}-z.
$$

Here $P$ subtracts the mean over the valid alternatives within each row. $C$ sums incoming edge probabilities, excluding an immediate reply from the destination when computing a new edge message. $A$ uses the current site states for queries, keys and values at every derivative evaluation. The [attention model](relation_attention.py) attends to every other position with learned weights. Edge rows use their source's attention signal. The centering removes an irrelevant additive constant and preserves all pairwise log odds.

Use the final site probabilities to forecast the next 256 measurements. Within that block update the local likelihood after every sign. On a new block retain the final $z$ and replace $L$ with the cumulative log likelihood. A last transition assimilates the final, possibly partial block before the contextual state lift. No sign may enter a forecast before the prediction that codes it. The initial prior and the cumulative observations enter separately so that a step does not deliberately multiply the same likelihood twice.

### Why this law is coupled and has a unique forward trajectory

The softmax derivatives are bounded. The count logarithm is evaluated at a strictly positive base on a finite alphabet, with a positive floor in software. On the compact product of simplices, the frozen attention operations are Lipschitz with fixed masks and positive normalization floors. Composition gives a Lipschitz forcing, and subtraction of $z$ is linear. Existence and uniqueness follow block by block for finite observations. No inverse follows from this argument.

For three different sites $i,j,k$ in a repeated region with at least two valid alternatives, consider rows $j\to i$ and $k\to j$. The first forcing contains the second row's probability. The reverse dependence is absent because $j\to i$ does not end at $k$. Attention in these two forcings depends on site rows only. Varying the log odds on the second edge increases one probability and decreases another. The componentwise log is increasing, and subtracting the mean preserves a difference between the two changes. Thus at an interior point with inactive numerical floors the edge-to-edge Jacobian block is nonzero and its transpose partner is zero. This rules out a Euclidean gradient field in these centered coordinates under the stated condition. A [directional test](test_sign_refresh.py) perturbs the two edge rows separately. It does not rule out a fast direct approximation.

## Which prediction failed?

The old rule forecast every coded sign from the literal prefix and changing local measurements. The new field should benefit if the other positions resolve a repeated word during the read. A direct predictor with the same observations could benefit equally. The comparisons below give every method all region bytes and **no** literal sign prefix. They target the complete 512 B measurement path at an average of 1,300 available bits inside a 448 B cap. Unused bits cannot be moved between records.

| Predictor | Mean ideal bits | Within estimate / 20 | Network calls | CPU seconds, forecasts |
|---|---:|---:|---:|---:|
| Original field | 1,307.95 | 12 | — | — |
| Original best direct, phase | 1,286.04 | 14 | — | — |
| Independent public prior | 1,450.58 | 2 | 0 | 0.24 |
| Updated field, two RK4 steps per unit | 1,134.61 | 16 | 1,248 | 8.03 |
| Eight direct phase steps | 1,132.07 | 16 | 1,248 | 7.79 |
| Eight tied updates | 1,132.26 | 16 | 1,248 | 7.79 |
| Eight tied updates, reset from prior | 1,137.40 | 16 | 1,248 | 7.78 |
| Single direct update | 1,115.71 | 16 | 156 | 1.17 |

[Paired calculations](sign_refresh_report.py) group four versions by source, with 10,000 draws, seed 645531 and six comparisons. The new field saved 173.34 bits [101.05, 287.01] over the previous field and 151.43 [93.43, 221.75] over the previous best direct. Giving the direct predictor the same feedback instead cost the field 18.90 additional bits [11.04, 30.58], simultaneous [9.75, 35.71]. Reselect direct methods in each draw. These changes include the new log-prior law and moving queries. They do not isolate the effect of recurrence by itself. All four versions of source 2 still exceeded the estimate, by 142–153 bits for the field. An independent global bit surplus cannot remedy a per-record shortfall.

## First physical packet

[Writer](refresh_fit.py) · [Interval implementation](refresh_wire.py) · [Pilot record](refresh-pilot.json) · [Isolation check](refresh_check.py) · [Packet tests](test_refresh_wire.py)

The first version uses 32 B for the method, geometry, count and checksums, 252 B for regions and 1,312 bits for the interval. The field and a single update recovered all 1,824 measurements and exact contextual states. The field had about 293.47 bits of unused interval precision and the single update 309.59, with no price reduction for that slack. The prior alone delivered 1,408 signs. Every reader restored the writer's expanded bytes from its own 448-byte packet inside the isolated worker. The program and count are paid header choices. The decoder uses no side stream. Independent programs are tested at fixed depth, with no trainable solver or inference-speed claim.

## How sensitive are the forecasts to integration error?

[Audit code](refresh_numeric.py) · [Five source paths](refresh-numeric.json)

On the five original field packets, freeze the **already restored signs** and re-evaluate the exact same observation sequence at higher precision. Relative to 12 double-precision RK4 steps per unit the largest absolute probability difference over the intermediate forecasts was 0.000540 for the two-step float32 implementation and 0.0000246 for four double-precision steps. At the endpoint the maxima were 0.000121 and 0.00000590. Both checks agreed on all 1,600 final pieces. The largest estimated length deviations were 0.0207 and 0.000978 bits. No agreement guarantee follows for untested records.

In the same comparisons 201,229 and 78,190 rounded initial weights at block starts differed from the reference. Replacing the numerical implementation during entropy decoding could change an interval boundary and destroy the rest of the stream. The released packet therefore specifies the numerical rule, and the decoder checks restored observations. The audit measures forward error conditional on an identical path. It gives no claim of cross-platform interchangeability.

The hardest excerpt exceeds its sign budget by fewer bits than the existing header occupies. A [smaller paid header](compact.md) tests the fixed overhead directly.
