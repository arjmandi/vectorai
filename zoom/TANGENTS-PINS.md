# Can retaining 32 directions exactly replace fitting a response?

[Main comparison](TANGENTS.md) · [Reader families](TANGENTS-FIT.md) · [Finite versus continuous result](THEORY.md#407-a-finite-set-of-observations-can-be-matched-exactly)

**15 December, after the first two fitting pilots.** This is an extra experiment. We have seen how many atoms were restored by the fallback of the batched correlation pursuit during fitting. It restored 106 and 90 of 128 in the first two pilots. We have not scored the new fits on the test requests. We will retain the original selectors exactly as defined, report this instability and add two separate controls. Neither receives a chance to change the primary comparison.

## Can exact calibration give good predictions elsewhere?

Take the first 32 unscaled probes of the same training sample. Make a separate dictionary for each head and book retaining the original key coordinates of at most 128 entries. Use [the construction](THEORY.md#407-a-finite-set-of-observations-can-be-matched-exactly) with positive weights and synthetic values to preserve the response, its log mass and both log-strength derivatives at all 32 probes. Numerical failure counts as a failure. Verify before and after rounding to the deployed binary32 format. Keep any smaller exact support at its true size. Also test mass alone with a subsequent *approximate* output fit, reusing the chosen keys and weights and the previous output-only ridge grid. Use the complete training and calibration panels for that regression. Report its advantage separately. The exact construction sees fewer distinct probes by design.

A variant can preserve the directions at the anchor probes while improving the other observations. When enough independent free parameters exist for an exact calibration, fit the extra values by constrained least squares on the full training panel. Check the numerical rank of the constraints. If the correction is not stable enough to pass a scaled residual of $10^{-7}$, keep the direct exact construction and count the event. The pilot, training and performance tables must distinguish the ideal construction from its implementation. Test every surviving candidate family on questions and new strengths as in the main study.

## Can we avoid restoring so many keys?

As a separate direct comparison, use a positive, regularized least-squares pursuit on **relative** mass. With $P$ the source attention probabilities on the full training panel, let $x_i=nP_i$ be a candidate column. Use the residual of predicting a column of ones. Select eight unused columns by the correlation with the residual, divided by the column norm. Use stable ties by position. Fit with a positive lower bound on each selected weight and relative ridge 0.001 toward equal weights. Use genuine nonnegative least squares on a Cholesky factor of the Gram matrix. Impose no upper cap. Repeat until exactly 128 or 512 source atoms have been selected. Restore the correct total population and refit the values using a zero prior. Choose an output-only ridge using the same four settings and the same withheld probes. This variant is ours. It has no claim to implement the authors' original LLM application.

These checks concern a small repeated attention function with known query vectors. Even a perfect value match on all 32 probes would leave the book's word order unresolved.
