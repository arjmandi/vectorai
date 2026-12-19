# Scoring the nonlocal equation

Written after the training pilot and during the 2,000-clause fit, before running the new through-reader comparisons. Only writer-side errors have been viewed for the first two fit families. The outcomes are exploratory.

The first new family of nine comparisons tests the dynamic model against the strongest **refit** among scheduled, frozen and direct attention at the same cap. The second family of nine tests it against the strongest **static** competitor including direct attention, static quantization, implicit coordinate networks and available task-specific controls. For each family test all of the following.

* Statement-state relative error on each of roles, negation and composition
* Answer accuracy on each of the same three tasks, counting missing answers as wrong
* Correct answers and exact evidence on both versions of the matched questions, all three topics combined
* Full hidden-state relative error on the two natural books pooled by summing energies and residual sums of squares
* Exact-position wordpiece accuracy from the same natural-book records with the same shared readout

Report ordinary 95% intervals and Bonferroni-adjusted limits over all 18 comparisons. Require positive lower endpoints, with gain positive for improvement. Use the same group resampling as previously, with seed 681927 plus the task number for 200 stories, seed 74592 for 512 scene pairs and seed 54092 for chapters stratified by title. Evaluate strongest rivals in each draw. Other comparisons are descriptive. No number here can replace the original primary outcomes. Agreement on ordinary answers alone has limited meaning if the restored evidence is wrong. Include wordpiece recovery by the clean training-only 64-channel discriminant, the true-state and projected-state controls, and a no-information predictor. No charge-free private readout.

Inspect 128 evenly spaced query rows using **all** keys for the initial and endpoint attention distributions. Report the mean total variation from initial to final, and from the position-only schedule at the endpoint to the complete endpoint. The latter holds the same final time and removes the recovered content in the logits. Also report the mean diagonal mass and entropy and the off-block value norm certifying nonsymmetry. These are diagnostics, with no row subsampling in reconstruction.

For the evolving model compare the accelerated read to the literal matrix equations and a high-accuracy DOP853 check on the same population. For large systems a binary64 reference may eliminate the known positional component using $z(t)=e^{-t}X$. It must still integrate the coupled content dynamics and use all keys at every derivative. This check is for numerical reliability only. Report errors, changes to discrete predictions and any failed verification. The content solver and production scores stay frozen.
