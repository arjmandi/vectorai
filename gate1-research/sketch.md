# Can attention use measurements of the target state directly?

**A bit spent on a disputed word restored “not”.** In one previously examined 320-piece excerpt, the same correction worked with a single direct update. Evolving the field left an extra error in the contextual states relative to the strongest direct method. This is a development diagnosis, with one source and no population interval.

[First attempt](sketch-probe.json) · [Changed allocation](sketch-clash.json) · [Numerical audit](sketch-check.json) · [Writer](sketch_build.py) · [Isolated reader](sketch_reader.py)

## What the writer sees

The [earlier observation](front.md) changed “his rendition was not released until 1992” to “his rendition was never released after 1992”. This check follows the adverb at piece 67. Two causes were plausible. The observation might omit the distinguishing bit, or the dynamic interaction might be too weak to use it. Make 64 observations of the true contextual matrix $H$, sacrificing the last 64 angular signs. For this excerpt the [record](sketch_wire.py) costs 32 header bytes, 252 bytes of ordered coarse regions, 1,248 angular bits and 64 contextual bits. Total 448 bytes with no padding. Every rule and measurement family has a paid code. No question, gold position, word identity or measured axis accompanies it.

From the paid prefix, form a local simplex at each position. The [first plan](sketch_probe.py) takes the 64 largest runner-up masses. It misses position 67. A second [plan](sketch_clash.py) starts with the 20 disagreements between the local prediction and one direct update. Rank them by the sum of the two margins in opposite directions and use the runner-up rule to fill the rest. The two competing labels at a disagreement are the two winners. At other sites take the local top two. The decoder independently constructs exactly the same axes from the prefix and shared assets.

Write $c_{i1},c_{i2}$ for the public three-layer conditional responses of the alternatives with neighbors fixed to the local leaders. The [frame](sketch_geometry.py) uses a unitless signed coordinate

$$
z_i(H)=\frac{2\langle H_i-(c_{i1}+c_{i2})/2,\ c_{i2}-c_{i1}\rangle}{\|c_{i2}-c_{i1}\|^2}.
$$

It takes values $-1,+1$ at the alternatives. Set $s=\mathrm{sign}(Bz(H))$, with a positive tie. Use $B=I$ or a fixed normalized Walsh matrix with public random column signs. Only the signs survive. Any off-axis target component at one measured row is invisible to this particular linear measurement, conditional on the prefix. Even the axis bit only distinguishes sides of a bisector. A mistaken pair can omit the truth.

## Where the equation actually couples

Use the [directed recurrence](cavity.md) on site and directed-edge simplexes. For site probabilities $q$, public vectors $v$ and a frozen contextual map $E$, define

$$
X_i(q)=\sum_a q_{ia}v_{ia},\qquad
L(q)=\sum_j\log\sigma\left(s_j[Bz(E(X(q)))]_j\right).
$$

At **each derivative evaluation**, [the new field](sketch_flow.py) recomputes queries, keys and values in $E$ and differentiates through its three attention layers. The frozen encoder uses windows of 128, including their own boundary symbols. The mixed signs and the older recurrence and learned attention can couple across windows. This family differs from the book particle model. The older attention guide stays fixed. The new contextual term recomputes the full forward and transpose derivative on evolving mixtures in each window.

Add $2\,\partial L/\partial q_{ia}$ to the site logits and corresponding outgoing edge logits. Retain the previous gain 0.7 on the learned message. With $P$ denoting a row softmax of the resulting logits, integrate $\dot q=P(q)-q$ from the local posterior, depth 3, eight RK4 steps. No source or target appears in $P$. The initial simplex is invariant under the exact law by variation of constants. On the compact product of valid simplexes each frozen layer, strictly regularized normalization and the clamped positive logarithms are Lipschitz. For this fixed packet the continuous problem has a unique trajectory. The final hard decision may still change discontinuously.

A gradient contributes to the logits. The whole law need not be a gradient. The [finite-difference audit](sketch_check.py) tested normalized zero-sum directions at eight selected sites. It chose the largest reciprocal disagreement at step 0.04 and retested the same pair at 0.02. At positions 95 and 97 the two cross derivatives were approximately −0.0000685 and −0.007194 for the axis law, −0.0000516 and −0.007611 for mixed. These are numerical evidence of asymmetry on the simplex, with the point chosen for diagnosis. The 8-step and 32-step probabilities differed by at most 0.000654 and 0.000787 respectively. No hard choice or path word changed even at four steps. This check provides no evidence of a need for a costly solver.

## Measured effects on one excerpt

Each cell gives first-choice pieces recovered after the UTF-8 path rule, then centered relative state error after the frozen lift. The comparison is within each fixed allocation. “Best” may use distinct direct programs for the two columns.

| Selection and signs | Field pieces / 320 | Best direct | Field error | Best direct | Field at position 67 |
|---|---:|---:|---:|---:|---|
| Runner-up, axis | 300 | 301 | 28.588% | 27.409% | never |
| Runner-up, mixed | 296 | 296 | 30.835% | 29.774% | never |
| Disagreements, axis | 302 | 302 | 28.616% | 28.593% | not |
| Disagreements, mixed | 297 | 300 | 31.142% | 30.512% | not |

The disagreement rule put 62 true alternatives among the 64 pairs. With axis signs the field and the single direct step both recovered all 62 and 240 other pieces, including both exact supports. With mixed signs the field recovered 58 of those 64 and 239 others. A single update recovered 60 and 240. The 32-update direct rule used the same number of full contextual derivatives as the field and obtained the best axis state error. A direct tilt without a contextual derivative also recovered 302 pieces. The hit on one denial is therefore attributable to a useful change in allocation. It cannot establish an evolution advantage.

The extra axis write from the already prepared prefix cost 0.278 s. Reader preparation and execution used 0.262 + 4.656 s for the field, 0.291 + 0.181 s for a single update. These pilot times exclude the original prefix fit, final re-encoding and question answering. Peak process RSS was 1,191,952,384 bytes. No new weights were trained. The follow-up [records](sketch-writes.json) fix all 21 variants on all five development sources, four versions each. Compare final states and answers in isolation, including the unmodified byte allocation. No test on reserved passages follows from this anecdote alone.
