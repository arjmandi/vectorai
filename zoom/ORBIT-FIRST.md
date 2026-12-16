# Can we change the head width calculation without changing the answer it computes?

[Motivation](ORBIT.md) · [Derivation](THEORY.md#569-the-trajectory-of-a-query-at-a-new-position)

## Diagnostic before a full trial

Use the first four training stories from [the previous plan](FOLIO-TRIAL.md). Open the questions **after** constructing all the memories. Never open answer keys for this test. Use the actual 4-bit model's embedding table, input normalization and first-layer attention projections on the CPU. The first layer is unusual because its content queries are independent of prior words. This exercise cannot answer whether a deep model still recognizes a story.

Compare a full bank with one that keeps 16 leading positions, 8 trailing positions and 192 selected interior positions per key-value head. All set sizes are per layer and head. Keep 384 probe positions across the text and all four query heads per group. Choose the interior keys with the largest peak conditional attention. Use four probe distributions.

1. Natural positions of the sampled story words. These probes are allowed to look at the entire prefix during fitting.
2. The **same content** moved to the first 128 positions after the story, cycling three times in a fixed order independent of the question.
3. The sampled positions in a teacher-forced repetition, using their absolute locations in the extended sequence.
4. The repetition probes with the same future rotation as the transported story probes.

For each distribution test the retained keys alone, the mass and response fit, a fit including the angular derivatives of both, and two ordinary samples at the sides of each center. Fix $h=0.5$ token. Use the [same mass solver and value penalty](FOLIO-PILOT.md). Report KeyDiff as an additional simple control.

## No explicit weights at serving

Take the angular fit on the transported story probes. Compare deleting all its biases, the [key-only fold](https://arxiv.org/abs/2610.36520), the corrected query with those same keys and the paired projection of §570. Repeat the three projections with and without the angular penalty. Use original retained values from this fit throughout to isolate the transformation. The published fold uses $h=0$ and its own calibration choices. The direct comparison here uses our probe distribution. It omits the paper's subsequent refit.

Form uniform empirical moments over probes and keys. Include all retained prefix positions and 64 evenly sampled original story keys with bias zero as a proxy for fresh suffix keys. Center once over those keys. Add 0.01 times the mean diagonal to each moment's diagonal, with a floor of $10^{-12}$ applied to the mean. For the reference direction apply the same rule to the centered query covariance including any derivative term. Deploy transformed keys and queries rounded to the source precision. Use float32 for head reductions. No query or key of the actual request informs the writer.

## Measurements

On up to twelve positions per question including first and last, use the real suffix and its causal mask. Report total squared errors in the output vector and angular derivative before the output projection, with total squared norms for scale. Include the effect of the boundary, the question and its preceding words. Also compare the transformed bank directly with its parent and measure mean squared **centered** logit errors, including the permitted suffix. Different numbers of positions prevent such a comparison to the full bank. Differentiate the ideal linear correction about the rounded central query, holding stored keys fixed. This is a local continuous diagnostic. It does not differentiate the rounding operation.

Report per-head and pooled effects, including degradations. Pool squared errors before taking square roots. The reference for the main error is full attention. For the extra error of folding it is the angular fit. The theoretical ordering on its own penalized criterion is a numerical check. It is not a predicted ordering of the first-layer output error. Do not compare CPU runtimes here with GPU service timings.
