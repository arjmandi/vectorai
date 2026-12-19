# Can removing a return path fix a false repetition?

**It fixed both words under three attention schedules and failed under the original strength. A direct update also fixed both.** The [first edge test](schedule.md) found that position 212 incorrectly favored *plenty* over *much* and sent that preference back to position 97. The intended word at 97 was *also*. These errors were separated by 115 positions in one 448-byte development excerpt.

[Reverse intervention](schedule-sender.json) · [One-record ablation](cavity-probe.json) · [All observations](cavity-stage.csv) · [Totals](cavity-summary.csv) · [Paired uncertainty](cavity-checks.csv) · [Failures](cavity-examples.json)

## The return path

Position 212 has five signs and two compatible choices. Initially it gives *much* 0.857 mass and *plenty* 0.143. Position 97 has three signs with four compatible choices. It gives *also* 0.522 and *plenty* 0.033. The single update at strength 0.7 already changes position 212 to *plenty*. A second coupled update can then feed an error into a new word.

To separate a one-way mistake from reciprocal reinforcement, [hold only the count sent from 97 to 212](schedule_sender.py) at its initial value, then rerun the trajectory. With falling attention the mass of *much* at 212 rises from 0.159 to 0.581. The mass difference *also* minus *plenty* at 97 goes from −0.0050 to +0.2165 and both winners become correct. Holding the reverse attention input fixed leaves both wrong. At constant strength 0.7 the count intervention raises *much* from 0.115 to 0.491. Both winners stay wrong. The loop amplified the mistake, and a one-way mistake survived outside the loop.

## Change the law at every position

The [new system](cavity_law.py) augments each site's probability state $q_i$ with a message $m_{i\to j}$ to each other position in its paid region. Their initial values are all the local posterior at $i$. Use the same frozen receiving queries and evolving keys and values as in the [schedule comparison](schedule.md), with log likelihood $\ell_i$, prior $\pi_i$ and context vector of scores $s_i(q)$. Let $B_i$ be the other members of region $g_i$ and write

$$
P_i(C,q,t)=\operatorname{softmax}\left(\ell_i+\log(4\pi_i+C)+a(t)s_i(q)\right).
$$

Then the equation for the sites and directed messages is

$$
\dot q_i=P_i\!\left(\sum_{k\in B_i}m_{k\to i},q,t\right)-q_i,\qquad
\dot m_{i\to j}=P_i\!\left(\sum_{k\in B_i\setminus\{j\}}m_{k\to i},q,t\right)-m_{i\to j}.
$$

This removes the immediate return through the count. Indirect returns and the separate attention path remain. Positive priors and softmax give existence, uniqueness and simplex invariance by the same integrating-factor argument as before. Including $j$ again leaves the subspace $m_{i\to j}=q_i$ invariant, recovering the ordinary law. Other controls in the one-record ablation hold the reverse contribution at its local value or exclude the entire count from each outgoing message.

### A nonzero asymmetric derivative

Take three distinct positions $k,i,j$ in the same region with two valid directions $u,v$. Vary $m_{k\to i}$ along the tangent vector $d=e_u-e_v$ and test $\dot m_{i\to j}$ against the same tangent. Write $c$ for the outgoing count plus prior and $p$ for the outgoing forcing probability. With the site states fixed, the derivative equals

$$
\frac{p_u(1-p_u)}{c_u} + \frac{p_v(1-p_v)}{c_v}
+ p_up_v\!\left(\frac1{c_u}+\frac1{c_v}\right)>0.
$$

This follows by multiplying the softmax Jacobian by the diagonal derivative of the logarithm. In reverse it is zero since the incoming sum at $k$ does not use a message ending at $j$. Thus the augmented vector field cannot be a Euclidean gradient on its product of simplices. This proof assumes the directed coordinates in the displayed equation. It gives no advantage over a direct update and no lower bound on solution cost.


At the first development input, the [numerical audit](scope-precision.json) measured 0.147870343 on the path from 46 through 6 to 2, and zero in reverse, at both perturbation sizes. It also checked the new law on four development records at 448 and 512 bytes and all four profiles. Eight single-precision RK4 steps and 64 double-precision steps agreed on all 5,120 first choices. The maximum relative difference in site probabilities was 0.000110 rounded up. This is a finite numerical check. Under falling attention the [one-record test](cavity-probe.json) using the new law recovered both *also* and *much*, giving 284/320 pieces against 286 for one direct update. At constant strength 0.7 both failures persisted even with the exclusion.

## Five development sources, all four versions

Use the [base packet](scope-pilot.md) at 448 bytes with no special sign allocation. Keep all signs, thresholds, positions and body bytes fixed. Charge a method, profile and policy code within the 32-byte header. The [isolated comparison](cavity_stage.py) covers two recurrence laws and four profiles. For each, the competing direct methods are one update, frozen messages, four full updates, eight fractional updates in phase, and 16 or 32 fractional updates in ordinary time. The 32-step control and the field each evaluate the map 32 times. Fractional updates mix the previous state with the fresh target. These controls can also be interpreted as explicit discretizations of the leaky probability law. The table asks whether integration beats the corresponding direct schedules.

| Count rule and attention | Field pieces / 6,400 | Best matched direct | Paired gain in points, 95% | Both fragments, field vs best direct / 20 |
|---|---:|---:|---:|---:|
| Ordinary, constant 0.7 | 5,668 | 5,740 | −1.125 [−2.250, −0.344] | 14 vs 16 |
| Ordinary, constant 0.35 | 5,678 | 5,701 | −0.359 [−0.906, +0.016] | 18 vs 20 |
| Ordinary, falling | 5,658 | 5,701 | −0.672 [−1.469, −0.031] | 16 vs 20 |
| Ordinary, rising | 5,689 | 5,701 | −0.188 [−0.875, 0] | 18 vs 20 |
| Exclude return, constant 0.7 | 5,680 | 5,740 | −0.938 [−2.047, −0.172] | 14 vs 16 |
| Exclude return, constant 0.35 | 5,710 | 5,718 | −0.125 [−0.531, 0] | 20 vs 20 |
| Exclude return, falling | 5,685 | 5,705 | −0.313 [−1.047, +0.031] | 20 vs 20 |
| Exclude return, rising | 5,712 | 5,712 | 0 [−0.547, 0] | 20 vs 20 |

The strongest direct across profiles recovered 5,740 pieces. With a requirement of 20/20 fragment pairs, a direct constant 0.35 schedule got 5,718 pieces. No field won any of the 32 simultaneous checks over 10,000 paired source resamples with direct reselection inside each profile. The best field left four marker losses outside the two graded fragments. The unmodified constant-0.7 choice still changed “rendition was not released” to “rendition was never released”. These are exploratory lexical measurements before the final contextual lift.

The [reader](cavity_reader.py) completed 1,120 isolated reads in 197.6 seconds including grading. For rising attention with return exclusion, reading all 20 versions cost 5.65 seconds for the field and 5.52 for the 32-update direct policy, with 3.85 and 3.73 seconds spent in their state updates. Peak process RSS was 808,452,096 bytes. Both stem from the same observation writes with 640 header bytes, 5,078 region bytes and 25,936 sign bits per setting across 20 records. This system also constructed 93,184 directed edges over the 20 versions. None are stored. They matter for memory and work.
