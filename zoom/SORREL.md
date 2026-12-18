# Can an answer measure over several lengths recover the missing evidence?

[Full pages](evidence/CARAWAY.md) · [Earlier placements](evidence/FENNEL.md) · [Planning](evidence/ANISE.md) · [New observations](BORAGE.md)

This is exploratory. The original full-page results are known. Prespecify the mechanism before the adapted reader's full-page accuracy becomes available. Do not select any parameter using the English TyDi QA transfer panel. Keep all original Natural Questions groups, crops and denials. Use training and selection separately.

## Scientific question

A short answer can be visible even when the exact positions were never proposed to the final chooser. A source score can cover a much larger region than any plausible short answer. Can we infer a single distribution on the article's possible answer intervals that agrees with observations at **both** scales? If so, how much does the resulting consistency help beyond simply giving a direct reader the better of these signals?

Take a fixed question and fixed stored page. Each distinct legal answer interval has a nonnegative reference weight. Include an outside state. A measurement is the probability that a specified interval contains every word of the answer. Containment sums must be monotone under inclusion and satisfy the joint constraints of a nonnegative measure. Independent scores at different resolutions need not. Treat the scores as noisy observations, not as ground truth. Fit an equilibrium law with explicit uncertainty on the observations. Charge every underlying neural crop and every solve. A direct, correctly normalized posterior, simple arithmetic pooling, product, a single local update, a matched direct fit using the same measurements, and the original and adapted portfolios must all be available as controls. Always make the best direct estimator available to the direct planner.

One interpretable target distribution first chooses a supported annotation and then places its whole marked answer. For multiple separate components a hull is a conservative proxy. When any one of several annotations can score, optimizing for a draw has a different loss from optimizing for their union. Keep the actual human scoring rule. Test these differences empirically.

## Diagnosis before evaluating a new solver

On the original selection, original full panel and later the adapted reader tabulate a nested chain of opportunities and errors for each allowance. For every eligible literal target ask where it fits after guarding the source, whether the same words fit inside a retrieved parent or crop, whether one proposed answer already covers them, and whether enlarging a proposed interval symmetrically could cover them. Also evaluate a full-sentence guard. Show the candidate mass on overlapping crops and independent containment violations. Distinguish an empty reader from a missing annotation, a loss to the guard, an effect of planning, and a failure of scoring. These are diagnostic ceilings using annotations, never candidates or service outcomes.

## Primary test

Use the original all-question, all-width complete-answer visibility metric and its normalized-title pairing. Also report whether answer pointers are accurate, supported in the view and paired with their source. Test both a shared control family and the strongest relevant alternatives at each width with 10,000 paired normalized-title draws. Require the three individual intervals and the across-width result, with a simultaneous check. Preserve source positions throughout. Judge the novelty of the field separately from any gains due to neural training, extra calls, more passages, looser segmentation or a changed planner. If the direct form ties or wins, do not credit the equilibrium with the improvement.
