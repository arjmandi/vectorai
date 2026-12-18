# Freeze a learnable distribution of exact answers

[Scope](LUPINE.md) · [Reverse equation](THEORY.md#1001-physical-endpoint-probabilities-from-a-reverse-field) · [Earlier reader calibration](ALMOND-READ.md)

**What is known.** Earlier runs already exposed the reference counts and the six-reader scores on the evaluation population. We inspected the numerical range of the first 128 fitting pages, with no labels. The three recent readers have much lower scores relative to their null logits than the older precision control. Use their pooled scores as the starting law, retaining the control as a feature. All new fitting targets come only from the fixed fitting group. One such page has one annotation.

## Input and target

Subtract the matched null logit separately for each crop, reader and endpoint. Use the log of the mean exponential across observations of one physical position. Take the average across local, shared and address training. Preserve the individual pooled predictions for learning. Keep the start and end masks. Use only the earlier 16 crops and all the original failures. A positive target is the complete, nonempty, ordered short answer if supported by [the exact rule](MULBERRY.md), with an exact round trip to original tokens. Otherwise teach no supported answer. Train the single-span comparator with a null target for sets it cannot represent. Do not remove any pages. No second-stage tree prediction of short answers enters the fit.

## Models

Use unpenalized fixed starting logits, equal to the averaged new reader signals limited to [−14, 6]. Use a default count log weight of $-3(k-1)$ for positive counts and zero for null. A learned model adds affine terms based on the fixed observations. Keep the endpoint features common to both ends, with the opposite end available through separate features. Use reader evidence and its disagreement, within-crop and page context, prior location, relative position, token cost and repetition. Count terms may depend on the question form, confidence, ambiguity and evidence of competing locations. Use at most 20 signed endpoint channels scaled and rounded to the nearest 1/127 in [−1, 1], and at most ten count inputs per positive cardinality. The rounding fixes the *feature construction* for all trials. Use double precision to solve, compute agreement, optimize and decode.

- **Direct.** Fit a complete-set law over the raw measured features.
- **Single.** Use the revised features below with at most one part. This gives a strong simple alternative for single-component answers.
- **Revised, primary.** Include information from the first law's reverse field. For example, divide a start marginal by its own positive factor to measure the aggregate support from other legal events. Compare with the corresponding class restricted to one span. Include all direct inputs.
- Also score the original fixed law, raw maximum endpoints and the earlier direct question-answering rules. A single forward and backward calculation admits a direct dynamic program. Evidence for the value of the *revision* requires comparing with the direct all-set fit. Gains over a smaller support alone do not identify their cause.

Fit by full-batch penalized negative log likelihood with a penalty of one half the squared Euclidean norm added to the **sum**, not the mean. Bound each learned endpoint coefficient by 1.4 in magnitude and each cardinality coefficient by 2.8. The log weights then stay inside the proved finite range. Fit with deterministic L-BFGS-B, up to 100 iterations, relative tolerance $10^{-10}$ and projected gradient stopping tolerance $10^{-5}$. Record the stopping reason, objective and projected maximum absolute gradient. Do not choose an iteration using a held score. Report any conditioning problems. Compare the gradient in random directions to centered numerical differences and compare normalized mass with the uncompressed equation on fitting examples. Record replays.

## Checks and reporting

Use one common directional score at every crop witnessing a physical answer. A hidden word inside a quotation invalidates coverage, even when it contributed no subword. Use the exact global mode among nonempty answers and its posterior mass. A selection threshold can abstain. Check all predicted boundaries with the original coordinates and budget. Keep a separate answer declaration for the selection thresholds, previous verdicts, highest-probability answers, confidence alternatives, and display tests before grading evaluation responses. Do not condition success on cases the model can represent.
