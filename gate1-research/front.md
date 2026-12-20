# Can the frozen encoder fix its own inverse?

**The writer fixed every demonstrated region exclusion. A single conditional update still beat the coupled reader on the repaired packets.** This is a development ablation with five previously inspected sources. Each has four versions, written independently. The 6,400 pieces per cap do not provide 6,400 independent examples. No held run uses this repair.

[Previous failure](cone.md) · [Gradients](region-gradient.json) · [Failed search](inverse-demo.json) · [Search controls](front-demo.json) · [Packet receipts](front-records.json) · [Results](front-screen.csv) · [Paired limits](front-screen-comparisons.csv) · [Per-record errors](front-screen.json)

## A distinction lost before the equation

The [earlier writer](angular_bias.py) estimated a lexical direction by a small number of local trials. It excluded the correct direction from 52 paid regions, including the beginning of *complication* and pieces of curly quotation marks. In two originals the first estimates missed 1 and 13 directions respectively. One more conditional test per site might miss a change involving several neighbors.

Let $E(X)$ lift proposed public input vectors $X$ through the frozen three-block encoder and let $H$ be the target. For $L(X)=\|H-E(X)\|_F^2/2$, the negative derivative in direction $D$ is
$$
-DL(X)[D]=\langle J_E(X)^\top(H-E(X)), D\rangle.
$$
This follows by the chain rule. The [writer](inverse_vjp.py) computes the vector on the right in one reverse differentiation per batch, including effects on neighbors. It ranks candidate replacements by the inner product with their unit displacement. That ranks *infinitesimal* decreases for equal-length motions. Neither the finite step nor the interaction of simultaneous changes is guaranteed to lower the loss. [Directional derivative and coupling tests](test_inverse_vjp.py) check signs, off-row effects and isolation across windows.

On the [two development originals](region_gradient.py), the correct replacement ranked first at all 14 mistaken positions. These were also the 1 and 13 largest row residuals. The differentiable forward pass exactly matched the frozen CPU reference. Three follow-ups separate direction from step choice.

| Writer diagnostic | First original, errors out of 320 | Second original, errors out of 320 |
|---|---:|---:|
| Initial local estimate | 1 | 13 |
| [Linear inverse, coarse search](inverse_repair.py) | 0 | 13 |
| Adjoint, same coarse search | 0 | 2 |
| Adjoint, keep individual improvements after changing 32 rows | 1 | 3 |
| Linear inverse, all prefixes up to 32 | 0 | 13 |
| [Adjoint, all prefixes up to 32](inverse_front.py) | 0 | 0 |

For the second original the biggest ratio of successive row energies occurred after 19 rows. The coarse length list was 19, 1, 2, 4, 8, 16, 32. It skipped the exact 13-row move. Changing the gradient after the eight-row move stranded two positions. A single gradient and a full prefix check achieved zero residual after 15 forward evaluations including the initial and all-32 trials, plus the differentiable evaluation. The matched linear search never improved on its starting value. These are selected examples.

## What survives a byte limit?

The [integrated writer](front_write.py) tries the full and filtered subsets, then each proper prefix, stopping at zero. It accepts only a strict decrease and permits at most six rounds. There are finitely many public-vector sequences, so even without the round limit a strictly decreasing path cannot visit the same sequence twice. Zero certifies a global minimum for this loss. It gives no uniqueness, minimum rate or assurance that the serialized result will be exact.

On all 20 versions, 56 wrong initial directions became zero before compression. Eight records changed at each rate. In the [record generator](front_records.py), an accepted change re-estimates the region and continuous signs from 90% of the proposed normalized direction and 10% of the initial continuous direction, then normalizes. Unchanged positions retain the previous estimates. The full derivative, proposal sequence, target residuals, changes and answers are never serialized. This remains a strongly lexical representation with a large shared public vocabulary. Each method pays its own 32-byte header, ordered regions, and every adaptive sign.

| Writer and cap | Header B | Region B | Sign bits | All bytes for 20 | Write seconds | Outside region | True direction matches every sign |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 448 | 640 | 5,078 | 25,936 | 8,960 | 14.38 | 52 | 6,336 |
| Checked 448 | 640 | 5,070 | 26,000 | 8,960 | 25.70 | 0 | 6,392 |
| Base 512 | 640 | 5,078 | 36,176 | 10,240 | 15.60 | 52 | 6,336 |
| Checked 512 | 640 | 5,070 | 36,240 | 10,240 | 26.65 | 0 | 6,392 |

Zero padding. The changed order code freed eight bytes overall at each rate. The writer gave all 64 bits back to the sign schedule. Times sum independent per-rate costs, including the common preliminary estimate, excluding target construction and disk I/O. Peak resident memory was 1,171,079,168 bytes. No weights were trained. The public direction, region, projection, order and attention assets are those of the [scope experiment](scope-registered.md).

## First choices from the serialized records

This [diagnostic](front_screen.py) tests the fixed hard endpoint, no reserved modifier bits and the full-strength [directed recurrence field](cavity_law.py). Ten direct rules receive identical observations. They include the count-only correction, a nominal unique-match decoder, one conditional update, frozen messages, four stacked updates and three fractional cascades. The column below compares the field with the strongest result for piece accuracy. The full contextual lift and question decoder come later. This diagnostic is not an end-to-end semantic score.

| Cap and writer | Field / 6,400 | Best direct / 6,400 | Paired field difference in points, 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|
| 448 base | 5,680 | 5,740 single | −0.938 [−2.047, −0.172] | [−2.531, −0.172] |
| 448 checked | 5,705 | 5,762 single | −0.891 [−2.016, −0.250] | [−2.531, −0.188] |
| 512 base | 6,340 | 6,340 prior | 0 [0, 0] | [0, 0] |
| 512 checked | 6,384 | 6,388 single | −0.063 [−0.188, 0] | [−0.250, 0] |

These are descriptive 10,000-draw paired source resamples, with all four versions together, best direct recomputed in each draw, seed 456712 and six-way Bonferroni limits. On the same field the writer gained 0.391 points [0, 1.016] and 0.688 [0, 1.938]. Repeated sources and prior inspection preclude a generalization claim.

At 448 bytes the checked field kept both supports in 15/20 versions. The single update kept 16, and the direct count model kept all 20 despite lower piece accuracy. At 512 the checked field and every direct method kept both supports in all versions. Coupled posterior calculation alone took 3.97 and 3.90 seconds per 20 repaired records versus 0.21 and 0.22 seconds for one update. The screen used 782,483,456 bytes at peak. These timings omit packet parsing, lifting, answer generation and verification. They cannot establish a service speedup.

## Why did the field lose a quote and two denials?

The [score trace](front-trace.json) examines all five original development records at each rate. The [trace code](front_trace.py) follows 44 positions selected for sign inconsistencies, misses in support, losses against one update or unresolved high-rate errors. On these positions the 32-step double-precision reference agreed with every eight-step decision on correctness. This audit does not establish accuracy on every position.

At 512 bytes, four errors on the third original all split multibyte punctuation. At zero-based site 19 the true text has “win ‘hearts and”. The recovered sequence has “win '�hearts and”. Two public directions fit the signs. The score for the correct fragment versus the erroneous apostrophe starts with −0.694 from signs and −3.856 from the prior. One update contributes +6.196 from other occurrences and −1.618 from attention, yielding a positive total of +0.028. The final update target still favors the correct direction by +0.031, but the **solution** ends with probability difference −0.0339. Its initial difference was −0.9767.

For $\dot q=R(q)-q$ the variation-of-constants formula gives
$$
q(T)=e^{-T}q(0)+(1-e^{-T})\bar R,\qquad
\bar R=\frac{\int_0^T e^{t-T}R(q(t))\,dt}{1-e^{-T}}.
$$
The weighted forcing difference is +0.0155. A different endpoint can fix this fragment. The three other high-rate misses have *negative* forcing differences from −0.842 to −0.835. The same change cannot fix them. A separate public byte-validity check is a testable alternative.

At 448 bytes the first original changes “his rendition was not released until 1992” to “his rendition was never released after 1992”. The second changes “machines at airports are not film-safe” to “machines at airports are easy film-safe”. The sign scores are essentially tied for these two substitutions. Attention contributes −1.925 and −2.796 on the first update, outweighing priors of +1.524 and +2.650 favoring *not*. A byte validity rule permits every word in these erroneous readings. Their missing distinction is semantic.
