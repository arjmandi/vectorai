# Forecasts for overlapping evidence

[Capture](GARDENIA-READ.md) · [Flow](GARDENIA-FLOW.md) · [Indistinguishable locations](ANEMONE.md)

The original 24 fitting books have 720 requests and at most one literal occurrence per request. All learnable trees in this stage are fitted **only** on those books. The 16 development books select an implementation. The 60 evaluation books have already been used for earlier studies, including a label-resolution study using the input addresses. All comparisons are exploratory. Keep every question and every measured aperture. No human answer, phrase, passage index derived from a mark or model fitted on development or evaluation labels can enter the features.

## Common observations

Use every raw one-, two- and three-cell logit together with its rank, competing scores at this location, the effects of adding or removing either end, and the strongest competing locations. Use sentence boundaries, length, quotation protection costs and lexical matches between each passage and the question. Use the already paid shortlist and the GUTEN features of a nearby core. Incorporate the eight original AZALEA word readings, with the held-out fitting-book folds used by that study. Omit readings where no paid core overlaps. The new direct and projected readers have identical measurements. An ablation removes aperture logits and all features derived from their values while preserving the geometry and previous inputs. This tests whether the new measurements add anything.

## Targets

- Train one binary predictor of the literal event that the entire marked phrase occurs in the aperture. These are unconstrained utility estimates $u$.
- Train one binary predictor of the mutually exclusive atom that the **smallest enclosing measured** aperture is this one. Fit also a conditional multinomial ranker over all atoms of requests with an observed occurrence. At inference weight the latter by the smaller of one and the sum of the binary predictions. This avoids treating every request as answerable.
- Use the existing GUTEN LightGBM training routine, one thread, the same base parameters and 120 boosting rounds per target. Include the same three heads on each ablation. No tuning on evaluation marks.
- Use the half-and-half average of the two direct atom predictions as the prior $r$. Compare these direct scores with the raw aperture logits, the unconstrained utility predictions, mixed differences clipped to nonnegative values, and the constrained projection at $\lambda=0$ and $\lambda=1$. The last uses both raw utilities and the direct prior. Require the numerical gap below $10^{-8}$ on every projected question.

Measure the squared error of the cumulative and point predictions separately. A theorem about joint squared loss is no guarantee of better retrieval. Any repeated-occurrence cases lie outside the theorem. Measure them anyway, using every true positive aperture and its minimal elements. Do not select among forecasts on those cases. A second decision before constructing displays specifies how to combine these atoms with the original full-resolution alternatives, the exact signed control and the selection test at 48, 112 and 224 words.
