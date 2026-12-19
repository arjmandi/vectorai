# Freeze a three-step choice with source preservation

[Commitments](SAFFRON.md) · [Generated alternatives](TARRAGON-PLACE.md) · [Full comparisons](TARRAGON-GRADE.md)

The first reader's page results, the earlier 887 selection results and the English transfer tradeoff are known. The adapted 7,830 screen grades have not yet been inspected. This is a follow-up. Do not select any parameter on English outcomes. Leave the 887 in their role as the development set, including threshold fitting. Any result on them for the new regression is in sample.

## Feasible displays

Take the 520 original, joint and interval layouts of the adapted reader. At each width deduplicate runs by source coordinates. Keep at most three excerpts. Check actual compliance with the earlier wide cue rule even when the generating policy used a narrower rule. A path has an edge exactly when every displayed run in the earlier menu is contained in the next display. Use the exact maximum of the sum of the three scores over the resulting graph. Retain all exact word offsets and the original question across the path.

Keep the reference layout specified in [SAFFRON](SAFFRON.md) as the feasibility witness. On every screen preserve the entire set of source positions of every visible public candidate, and every visible component of either independent or layout-specific accepted literal. Verify this by identity, not a count. The other treatments preserve only the pointers or nothing. Also compare giving direct scores the same full menu, restricting generation to direct layouts (with the reference fallback explicitly marked), optimizing each width separately, and repeating the comparison without the wide constraint. Unprotected baselines remain in the comparison. A constraint that uses a common solved screen is a shared computation. It is not a cheaper independent reader.

## Scoring and learning

Measure each proposed display by summing covered posterior mass over the full interval space. Do not use the capped list as the measure of coverage. Give the direct and field variants the same underlying evidence. Compare simple direct arithmetic and geometric combinations, crop-only and first updates, including both temperatures. Give every trained rule access to direct proposal coverage, passage and crop features, run lengths, visibility of the accepted answer, and direct interval evidence. Add solved interval evidence only to the extended model. The fixed field score is covered mass at the primary temperature and unit reliability. The main learned comparison uses the full set of signals with source commitments. Keep it even if dominated.

Fit on all 887 selection questions using squared error in **differences between screens**. Use every distinct same-width choice, weighting each question and width equally. Center features and labels within the choice set. Solve ridge regression in the original bounded feature coordinates, with regularization $10^{-4}$ in units of mean squared error. Fit separate human-complete-answer, human-complete-passage and jointly supported answer targets. The primary score uses the answer target. Compare the same direct regression, additive/contextual objectives, additional penalties, and untrained alternatives. Layout-specific labels are unavailable outside fitting and the separate grade. Never pass a true address to path generation or filter choices by whether they happen to be correct.

## Reading the result

Compare all sealed outcomes against the prior direct choices across readers plus the new direct rescoring rules, reselecting at each width in each paired bootstrap draw. Report gains against the initial commitment separately, with the number of short-answer and associated-passage wins and losses. Audit the constraint on every question and at every level. Compute a separate answer-key upper bound over this exact graph after prediction. Keep the 7,830 denominator and declare the maximum over hypothetical paths an oracle.
