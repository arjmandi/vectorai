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

## One-pair diagnostic

[Receipt hashes](protected-pilot-check.json) · [384 checks](protected-pilot-audit.json) · [All methods](protected-pilot-summary.csv) · [Changed pieces](protected-pilot/) · [Packet format](protected_wire.py) · [Interventions](protected_map.py)

The same seen pair has 522 pieces per version and eight changed year positions. Each schedule and variant reads its own hard-decision packet. The [runner](protected_run.py) verifies the target, schedule bytes, all original method counts and every original edited position against the regional screen. The grader sees piece identities only after these choices. It rules out a nonlocal change under a terminal correction, single update or frozen target. Every law, including a direct stack, gets the same option to protect or hold. The original direct readers remain eligible. The first pair supplies no estimate of between-source uncertainty.

| Bytes per version | Profile and offsets | Protected / 1,044 | False protections | Original field | Terminal only | During evolution | Held local | Best direct |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 704 | Active, on | 468 | 0 | 892 | 894 | 895 | 895 | 904 |
| 704 | Active, off | 495 | 4 | 906 | 906 | 906 | 906 | 918 |
| 704 | Broad, on | 476 | 0 | 918 | 918 | 918 | 918 | 918 |
| 704 | Broad, off | 495 | 2 | 896 | 894 | 894 | 894 | 903 |
| 768 | Active, on | 889 | 0 | 1,019 | 1,019 | 1,019 | 1,019 | 1,034 |
| 768 | Active, off | 852 | 0 | 1,008 | 1,008 | 1,008 | 1,008 | 1,017 |
| 768 | Broad, on | 867 | 0 | 1,032 | 1,032 | 1,032 | 1,032 | 1,032 |
| 768 | Broad, off | 879 | 0 | 1,033 | 1,034 | 1,034 | 1,034 | 1,038 |

* At 704 B with active offsets the original chose **realized** at position 84 before the edit. The terminal correction left it alone. Both in-trajectory changes recovered **decided** there. The site was outside the protected set. All three corrections also recovered **nationwide** in place of **decades** at 184 in both versions. Which sites drove the change at 84 is still an open question. The paired date count stayed at 7/8 for the field and the best direct method.
* With broad measurements and no offsets at 704 B, protection forced **wouldn** in place of a correctly read hyphen at 473 in both versions. Inside the trajectory this changed the incorrect **Super** at 474 to another incorrect guess, **3**. The target there was **2**. Paired dates stayed at 3/8 versus 4/8 direct.
* With the same broad schedule at 768 B, protection corrected **2018** to **2015** at 433. This raised paired dates from 7 to 8, tying the prior. The terminal correction did it too.

These are first choices before contextual reconstruction or QA. The maximum measured probability-inequality violation was zero. One unprotected recovery supports checking transmission, while the losses reject the inference that all uniquely matching directions are safe to fix. The seven-pair diagnostic uses the same fixed schedules.

## Which position changed the decision?

**Protecting row 184 alone changed the unprotected decision 100 positions away.** This is a within-record effect on the first development pair, selected for analysis after the pilot. Eleven of the fourteen original direct methods already chose the correct word at 84, including the local prior and one updated message. The movement through attention is real on this example. The relationship was recoverable directly.

[Intervention code](protected_path.py) · [Raw probabilities and endpoints](protected-path.json) · [Original 704-byte packet checks](protected-pilot/00-704-before.json)

Replay the pre-edit record under the active schedule with offsets. Five measured signs left two matching directions at position 84. Report probability of **decided** minus that of the strongest other direction after four RK4 steps. All values use the exact same 704-byte observations.

| Rows protected during evolution | Count | Final margin | Choice at 84 |
|---|---:|---:|---|
| None | 0 | −0.000653 | realized |
| Only 184 | 1 | +0.001626 | decided |
| All eligible except 184 | 232 | −0.000653 | realized |
| Within 12 positions of 84 | 11 | −0.000653 | realized |
| Farther than 12 positions | 222 | +0.001626 | decided |
| All eligible | 233 | +0.001626 | decided |

Rows 84 and 184 are in different regions, so the count at 184 cannot enter the count sum at 84 directly. None of the three positions in the recipient's region is protected. To check for **indirect** effects, first record the count vector and attention output at every derivative evaluation of the unprotected run. In a separate replay, substitute either component from that trace at the corresponding stage. This cuts the response of just that component to the intervention. The recorded trace is for causal diagnosis only. It never enters a competing reader.

| Replayed input during protection | 4 steps | 16 steps |
|---|---:|---:|
| Neither | +0.001626 | +0.001423 |
| Original counts | +0.001007 | +0.000803 |
| Original attention | −0.000653 | −0.000855 |
| Both original | −0.000653 | −0.000855 |

The attention response was necessary for this change in the tested interventions. Counts amplified the margin but were dispensable. The effect can involve intermediate positions. These interventions do not establish that the specific edge from 184 to 84 carries it alone. Four, eight, sixteen and 32 RK4 steps each gave opposite signs with protection on and off, in float32 and float64. With 32 double-precision steps the margins were +0.0014241 and −0.0008536. This is a numerical check on two observed decisions.

The second case gives the adverse control. Under broad measurements with no offsets, the unobserved row 474 had 49 matching directions. Protecting only 473 produced the same change from **Super** to **3** as protecting all 246 eligible positions. Excluding 473, or fixing attention to its unprotected values, kept **Super**. Both alternatives missed **2** at every tested precision and step count. The intervention has a transport mechanism even when its information is wrong. The two diagnostic replays and their controls took 28.54 s with peak RSS 1,270,284,288 B on the first Mac.

## All seven development pairs

**Protecting local decisions during evolution changed five unprotected first choices across the eight schedule and rate combinations. Three became correct, two stayed wrong. None was an edited date.** The same unprotected effect that was visible on one example did not improve paired date recovery over the cheap terminal correction anywhere in this sample.

[2,688 verified reads](protected-dev-audit.json) · [Per-version observations](protected-dev/) · [Program and input checks](protected-dev-check.json) · [Raw scores](protected-dev-summary.csv) · [Paired contrasts](protected-dev-contrasts.csv) · [Aggregation](protected_report.py)

Each row below measures 7,288 first choices across two independent versions of seven sources. The edited column scores *both versions correct* per changed position out of 62. The eight rows reuse the sources. The protected column shows the count and, in parentheses, the number with a wrong local winner. The best direct column recomputes the maximum among the 14 original direct readers and 15 extra direct interventions. Ties are retained. The final column is the field with in-trajectory protection minus this maximum on first choices, in points.

| B | Profile, offsets | Protected (wrong) | Original field | Terminal only | During evolution | Best direct | Paired dates, field / direct | Difference, paired 95% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 704 | Active, on | 3,995 (4) | 6,500 | 6,501 | 6,502 | 6,517 | 58 / 59 | −0.206 [−0.669, −0.068] |
| 704 | Active, off | 3,977 (7) | 6,536 | 6,540 | 6,542 | 6,555 | 56 / 56 | −0.178 [−0.703, 0] |
| 704 | Broad, on | 3,489 (8) | 6,586 | 6,578 | 6,578 | 6,588 | 32 / 34 | −0.137 [−0.285, −0.041] |
| 704 | Broad, off | 3,703 (8) | 6,508 | 6,502 | 6,502 | 6,525 | 42 / 43 | −0.316 [−0.685, −0.110] |
| 768 | Active, on | 6,172 (0) | 7,180 | 7,180 | 7,180 | 7,203 | 62 / 62 | −0.316 [−0.779, −0.096] |
| 768 | Active, off | 6,012 (0) | 7,122 | 7,124 | 7,124 | 7,133 | 62 / 62 | −0.123 [−0.411, −0.042] |
| 768 | Broad, on | 6,201 (2) | 7,231 | 7,229 | 7,229 | 7,237 | 59 / 59 | −0.110 [−0.273, −0.027] |
| 768 | Broad, off | 6,203 (2) | 7,226 | 7,227 | 7,227 | 7,230 | 61 / 61 | −0.041 [−0.205, −0.014] |

The only two unprotected gains beyond the pilot were **having → have** at 57 in both versions of collection 2, active without offsets at 704 B. They are two observations within one source. The difference from terminal correction was +0.027 points [0, 0.082], simultaneous [0, 0.136]. The corresponding pilot-inclusive gain with offsets was +0.014 [0, 0.041], simultaneous [0, 0.069]. There were no other gains outside the protected set. In contrast, the 704-byte broad profile with offsets locked in eight errors the field had solved. The direction of the effect depends on whether the underlying sign matches are reliable.

All 10,000 paired draws keep complete sources together and choose the best eligible direct rival again. Seed 272923. Simultaneous limits cover 64 contrasts over two rates, four schedules, two outcomes and four comparisons. Neither a selection policy nor a deployment decision was fitted from these results. The simultaneous limits for the active 704 B comparison with offsets were [−0.922, −0.054] points on first choices and [−8.621, 0] on paired dates. At the two rates all protected endpoints preserved their winners. The largest numerical excess above the probability bound was 1.20 × 10⁻⁷ or less.

The 14 active records at 704 B used 448 header bytes, 5,612 region bytes and 30,368 sign bits. At 768 B they used 37,536 signs. The active 704 B schedule with offsets took 13.26 s to write after encoding. Through first choices only, protected evolution took 3.35 s and a direct update with terminal restoration took 1.93 s. These stage times came from concurrent work on the second Mac. The complete comparison spent 558.81 s with 1,354,301,440 B peak RSS. The code used the same public directions and message network and no training. This diagnosis does not score a contextual endpoint or final answer.

**Decision.** The local constraint grants a useful intervention and a wrong-winner failure mode. Its externally transmitted benefit on these data is too small to justify another reserved panel of this design. A more promising test should spend information where distinguishing one alternative changes the interpretation of several positions, with a matching direct method allowed to make exactly those same observations.
