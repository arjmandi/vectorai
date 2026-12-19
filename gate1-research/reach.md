# Can depth ever change this hard readout?

**Two 896-byte development records pass an all-depth comparison at every position.** In both orders of collection 5, all 491 local choices are correct. Both the coupled and local readers produce the same initial-to-final hard choices. The stronger test below gives a reason to expect this for the entire continuous trajectory. The proof is conditional on valid inequalities. The reported numbers use floating point and are subject to numerical error.

[Paired example](reach-complete.json) · [All 28 records](reach-results.json) · [Tightening by stage](reach-stages.csv) · [First measurement](reach-pilot.json) · [Attention refinement](reach-local.json) · [Independent tests](test_reach.py)

## What changes scientifically?

The [first sufficient condition](margin.md) allowed every sender to choose any valid direction and every head to weight the senders arbitrarily. This admitted combinations that the dynamics cannot reach. Here the probability dynamics restrict the next set of values, counts and attention weights. Every step tightens bounds on the **same trajectory for all finite depths**. None of these steps changes or fits the differential equation.

For these earlier [date-swap packets](counter-screen.md) the hard lift chooses the public direction with greatest mass at each position and re-encodes the resulting sequence. If all winners are fixed, this input to the contextual blocks is identical for every depth. A direct decoder can just take the initial local maxima from the same observation bits and run the same blocks. Consequently the whole hard state and every deterministic answer are identical at all depths under the comparison assumptions. The argument does not imply the posterior is fixed, does not cover a soft lift and says nothing about a question head that can inspect the internal trajectory.

On the [two-record check](reach_complete.py), the fourth position-specific pass covers all 491 positions on each side. The smallest initial probability gap is 0.99972855 on both. After six passes the worst lower logit estimates are 2.09696 and 2.07109, both at position 472. A separate numerical integration at depths 0.25, 1, 3, 6 and 12 found zero changed choices. This example was selected after inspecting the full development table.

## Four increasingly restrictive bounds

Let $a_i$ be the unique local winner and $P_i(q)$ the target in the [equation](relation-law.md). Write $g_{ib}$ for any valid lower bound on its logit difference for $a_i$ against $b$. The unknown path solves $\dot q_i=P_i(q)-q_i$ and starts on the probability simplex.

**1. Pass log odds to probabilities.** Throughout a domain containing the path,

$$
P_{ib}\le\frac{1}{1+\exp(g_{ib})},\qquad
P_{ia_i}\ge\frac{1}{1+\sum_{b\ne a_i}\exp(-g_{ib})}.
$$

The first follows by retaining two terms in the denominator. The second keeps all competitors. Because $q(t)$ is a convex combination of $q(0)$ and previous targets with an exponential kernel, the maximum of the first bound and $q_{ib}(0)$ bounds $q_{ib}(t)$ from above. The minimum of the second and $q_{ia_i}(0)$ is a lower bound. Also subtract the total upper competitor mass from one for a lower bound. The [probability implementation](reach_box.py) propagates these intervals into the sums of all other occurrences of the same region. The logit floors stay in place.

**2. Restrict the sender directions.** Retain the local winner and enough alternatives at each position that the discarded **upper** masses sum to at most 0.005. Keep a bound $\delta_i$ on that discarded mass. Replacing it by winner mass moves any linear feature $F$ by at most

$$
\delta_i \max_b \lVert F_{ib}-F_{ia_i}\rVert_2.
$$

This follows by the triangle inequality. If the winner has mass at least $l_i$, a retained feature must lie in the convex hull of $l_iF_{ia_i}+(1-l_i)F_{ib}$ over retained alternatives. The preliminary global test uses the larger unanchored hull, a union over all senders per head and an allowance for the discarded fraction. It can only tighten an existing bound. The next test uses the individual anchored hulls.

**3. Keep the actual attention geometry.** Per head, queries and keys are affine features of each site's simplex coordinates. The center part of the query is fixed. Include the inverse square-root scale in the query. A bilinear expression on a product of convex hulls has its extrema among pairs of generating points. Compute the minimum and maximum query-key score over each retained pair of sites. Widen it by $\epsilon^Q_i N^K_j + N^Q_i\epsilon^K_j$, with the two error radii above and $N$ the maximum norm over all alternatives at that site. This follows by adding and subtracting the retained query dotted with the full key. Add the actual learned offset bias and distance penalty. Self weights are zero.

For a proposed linear test direction, maximize the projected value over each sender's anchored hull. Add $\delta_j$ times the gap from the projected winner to an upper support bound over all alternatives. This gives per-sender upper scores $v_j$. If the unnormalized attention weights are in $[L_j,U_j]$, the head's contribution is bounded by

$$
\max_{L\le w\le U}\frac{\sum_j w_jv_j}{\sum_j w_j}.
$$

For a fixed candidate value $z$ the sign test maximizes $\sum_j w_j(v_j-z)$. Hence an optimum uses upper weights above the optimal mean and lower weights below it. Sorting $v_j$ in descending order and testing every prefix attains this maximum, including tied values. The [attention code](reach_attention.py) applies this separately to every head, with the two earlier bounds on the nonlinear branch. Allowing independent extremes overestimates the maximum even when a sender's key and value are correlated.

**4. Intersect and repeat.** The product simplex contains the path initially and for all later times. Given any such enclosure, the first three steps give a valid lower logit contrast for the entire path. Taking the maximum with all previous lower bounds maintains that property. This is induction on refinement rounds. There is no assumption of convergence or of the fixed point being stable. For each strictly positive final contrast, $P_{ia_i}>P_{ib}$ everywhere along the path. Positivity of the exponential kernel then keeps $q_{ia_i}>q_{ib}$ for every finite depth. Each row passes only if every competitor does.

## Observations

| Stage | 768 B, all | 768 B, changed | 896 B, all | 896 B, changed |
|---|---:|---:|---:|---:|
| Initial global hull | 454 | 14 | 4,402 | 103 |
| Add bounded counts | 815 | 29 | 5,587 | 115 |
| Three restricted hull passes | 1,289 | 38 | 6,123 | 122 |
| One position-specific pass | 3,365 | 88 | 6,826 | 124 |
| Six position-specific passes | **5,080** | **105** | **7,164** | **124** |
| Total positions in both orders | 7,288 | 124 | 7,288 | 124 |

This is a deterministic check of all seven previously measured development pairs. The counts apply to these records. The comparator itself uses only the paid data and public parameters. No protected position changed in deployment, no protected local choice was wrong and the two float32 versus float64 local disagreements at 768 bytes were unprotected. At the lower rate 113 numerical winners actually changed. The [paired direct benchmark](counter-modes.md) recovered 7,203/7,288 with recurrence updates against 7,180 with the field. The other 2,208 unprotected positions need not be changeable or recoverable. The [false negation](polarity.md) at position 159 of collection 1 is one of the unprotected cases.

The [sweep](reach_sweep.py) took 161.36 seconds and peaked at 1,015,021,568 bytes of process RSS. It used the existing records without extra document bits. This is an analysis cost, unsuitable as evidence for a serving speedup. The float64 routine uses a $10^{-5}$ logit buffer and small numerical widening. It has no directed rounding guarantee. The [tests](test_reach.py) compare the ratio to enumeration of all corners on small examples, check grouped dot products and compare bounds against sampled trajectories. A useful next test is a separately verified enclosure for an entire record, with explicit numerical error accounting.
