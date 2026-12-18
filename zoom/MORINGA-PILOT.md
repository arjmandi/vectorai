# Can we afford to bound the complete predicted layout?

[Algorithm](MORINGA-SOLVE.md) · [Unmarked observations](KAPOK-INPUTS.md)

Use the first 128 original fitting questions in bank order. Keep the 96-tree `complete` score with evidence initialization, independently of selection or evaluation. Condition on the proposed addresses. Include the fixed 48-word wider-guard pin where possible. Do not join any reference annotations. The input features refer to previously used fitting questions. This pilot tests numerical correctness and cost only.

Compare 1, 5, 9 and 17 independent re-optimizations for the coupled and within-width allocation and for the cyclic control. Also try the one-step endpoint relaxation and the contiguous hull heuristic. Keep the timing for each procedure separate, with the same model predictions and integer masses. Report elapsed CPU-host wall time during other work, number of calls, first equality of the bounds, final gap, input rounding, and improvement of a feasible path over the first. Recompute every final score using the actual original intervals. Check every nested inclusion, cost, cut and pin. Recreate every numerical summary from a new pass over the inputs.

Choose the smallest cap of 5, 9, 17 such that final mean coupled gap is within 0.001 total predicted utility (on a 0 to 3 scale) of 17 and equality is certified on at most five fewer pages. At 17 this is automatic. This choice controls cost and certifiability. It cannot optimize an answer count. Keep the controls at the same cap for evaluation. Time and upper bound are separate diagnostics.
