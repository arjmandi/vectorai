# Can we recover missing paragraphs without breaking the existing reading?

The [three fitting models](RECIPROCAL-FIT.md) are complete. Numerical predictions are in progress. No new development grade has been computed. We have seen other studies on these same books.

## Equations and diagnostics

Use the positive logistic marginal probabilities $p$ and directed conditional rates $K$ estimated by the trees. Store binary32 logits before calculations in binary64, clipping logits at ±24 for substantial outliers. For each unordered edge $i,j$, form the target $r_{ij}=\log(K_{ij}/K_{ji})$ and weight $w_{ij}=\sqrt{p_i p_j K_{ij}K_{ji}}$. Minimize
$$
 \tfrac12\sum_i p_i(z_i-\log p_i)^2
 +\tfrac{\lambda}{2}\sum_{i<j} w_{ij}(z_j-z_i-r_{ij})^2.
$$
This is **Gradient**, the primary model. **One** takes just the first simultaneous diagonal correction starting at $\log p$. **Separate** solves the same problem using the earlier ablation without joint word features. **Smooth** sets every difference target to zero but preserves the weights. **Flow** solves $x=p+\lambda(K^\top x-\mathrm{diag}(K\mathbf1)x)$ and ranks by $\log x$. Compare its first diagonal correction as well. **Incoming** uses only $\log(p+\lambda K^\top p)$. Record the residual bound and the first-step displacement for each full equation. A small residual only measures the fidelity of a solve given its forecast.

Include the unadjusted **Direct** $\log p$, as well as a control with that same predictor limited to the old eligible nominees. Include **Filtered**, which simply removes old nominees under 30 words. For the two restricted controls there can be fewer than 512. Report the actual number available, letting the rest of the slots stay empty. Also include the unmodified **Start** order, the score using the larger original contextual encoder on those same 512 proposals and the previously fitted **Paid** reader with 64 extra inspections. The latter is a test-only external control with its earlier price of 0.75. Its score already used development labels in the original fit. Record the established 96-review alternative at 1,024 words separately. Count every test input. The auxiliary runtime figures start after the prior ranker's predictions. They are unsuitable for whole-service ratios.

## Selection

Select separately on the eight development titles. First fix the strength of each equation from 0.25, 1, 4, 16, 64. Use the same strength for its fixed-depth and word-budget displays, except for an extra matched comparison of One at Gradient's strength. Optimize an equally weighted mean of two objective values at 32 items. The first is mean complete plus half fractional evidence on the mapped group and the second is the same on mapped four-source questions only. Both average first within title, then equally by title. Favor the smaller strength on ties. **No** post-selection choice between the methods.

At this chosen strength use a price of 0, 0.25, 0.5, 0.75, 1 or 1.25, multiplying the logarithm of $\exp(w/1024)-1$ for each length $w$ in words. Subtract the charge from the log score for that passage. Use the original score for Start, Filtered, Contextual and Paid. Select the price for each method by the same two-group reward averaged across the four locked views at 128, 512, 1,024 and 4,096 words. Ties favor the smaller price. Do not select any price for Paid. Use the same price for the independent single 1,024-word display. Sort ties by paragraph address. Preserve all earlier paragraphs and greedily scan in order, admitting whole paragraphs when they fit and revisiting skipped ones at larger budgets. Cap the independent 1,024-word display at 32 passages. Count all qualifying paragraphs for the four nested views.

## Evaluation

Lock numeric addresses before consulting any evaluation references for the new outputs. Measure complete, partial and any evidence, words, selected addresses absent from the old pool, successes involving such an address, and additions without dropping earlier material. Include the 19-work mapped group, its four-source subgroup and the all-arrival sensitivities. In an additional audit report gains on requests where the previous set of 512 itself excluded a required location. A 32-paragraph view is different from a 4,096-word view. Do not combine them.

Predefine 16 principal comparisons of complete evidence. At 32 paragraphs on four-source requests, compare Gradient to Start, Filtered, Direct, One, Separate, Flow, Contextual and Paid. Compare Gradient to Direct and Paid on all mapped requests at 32. For the nested 4,096-word display compare Gradient on all mapped and on four-source requests separately against Direct, Contextual and Paid. Report two-sided percentile intervals with a common Bonferroni correction across the 16 contrasts on 20,000 paired title resamples, seed 87241. Preserve failures and identify the strongest comparison. The five-point target refers to the difference over Start on the mapped four-source group at 32. A method-specific contribution also needs evidence over Direct and simpler controls with access to the same observations. Numerical and model ablations are diagnostic.
