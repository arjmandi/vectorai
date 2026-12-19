# Can a bounded value fit recover a new question?

[Proposed update](BARY.md) · [Test of numerical claims](evidence/BARY.md) · [Grouping diagnostic](evidence/MATCH-DRIFT.md) · [Reference procedure](MATCH-TRIAL.md)

## Data and comparison

Reuse the same first four **training** stories and their 66 questions for method development. A prior experiment on this panel motivated the bounded fit. The full development split remains reserved. Use the same Qwen3-4B model, suffixes, answer positions and complete prefix, and the same 512 calibration positions from the repeated story as in the earlier pilot. Build each story's memory before opening its suffix file. After the four receipts have been sealed, verify them and grade the whole group. Only aggregate scores and numerical diagnostics are released.

Keep sixteen leading and eight trailing positions. For the primary comparison keep 192 more positions per head on average, with the published relative allocation and identical RMS selection as the earlier off-policy reference. Do not select a grouping using model scores. Prefill an ordinary full cache once. Charge every reader the time for all stages it needs, including all of prefill, replay, selection, fitting and packing where applicable. Keep the four ready controls of the previous trial, including the eight-token header. Report cold setup separately from serving on a ready memory. The order of readers is shuffled for every request. Use the same native and immutable checks as in the earlier pilot.

## Comparisons on the identical support

1. Retain the original values and omit the extra weights, or add log weights corresponding to equal shares of the original number of interior positions per head.
2. Fit the public reference locally as before. Also leave its biases unchanged and either clip each fitted coordinate to the source range or replace the value solve by the earlier ridge fit. Pay for the complete public fit and the extra work in those two diagnostics, even if an optimized implementation could have skipped the original value regression.
3. Refit both mass and value with the earlier relative and angular methods.
4. Use constrained moments with weight power 0, 1 or 2, and 1, 4 or 16 whole steps. Use the ordinary flow for all nine. With power one also try the half-token angular augmentation at the same three counts. **Primary is power one and a single positive step**, named `share_1_1`. This equals the direct redistribution before rounding. Treat the other fits as sensitivity checks.
5. For a test beyond the public support, compare the simple one-step method with a raw selection and a relative fit on the same per-story energy allocation, using single-pass forecast probes. They pay the recording cost and their own projection cost, with no second reading of the story. Check that the ordinary prefix equals the recorded prefix.

## Numerical behavior

Use suffix-first grouping in all the uneven readers. The sole exception is an exact copy of the public fit served with prefix first to bridge the earlier trial. Use fee 128 for the principal grouping. For both the unbounded reference and the primary bounded proposal, use the same coefficients with no padding and with one group per layer. Flag and retain any score difference under regrouping, even if no answer changed. A discrepancy above 0.5 in the native versus immutable comparison interrupts the trial. A regrouping difference blocks a claim of exact parity. The group checks are diagnostic and never result in a change to the list of methods or which one is primary.

Verify that every compact head has the exact selected keys in the same order within each comparison. Verify equality of the fitted biases for the two diagnostics using the reference. Record the largest absolute original and fitted coordinates, number of coordinates beyond the source box, smallest and largest bias and size of the support. Exclude untouched boundary entries and masked padding. A single projected or clipped value outside the box fails the corresponding claim. Perform this audit after the timings. Include all methods in a new first-question error check on the full trajectory.

## Main outcomes

Report the same time, physical size, arithmetic, full-answer agreement, accuracy, hard accuracy and four-score divergence as in the previous trial. Highlight the primary method's divergence versus the public fit, ridge control and relative fit at the same allocation. Check whether more whole steps or derivative observations improve transfer. A lower local error will count separately from better final answers.

A 384-token warm check uses 96 calibration positions, 32 interior entries on average, and two suffixes truncated to 48 tokens before measuring the four complete stories. It checks all methods and is never pooled with them. Use a single device process for the pilot and a separate process to verify and grade. No conclusion of superiority is possible from four previously examined stories.
