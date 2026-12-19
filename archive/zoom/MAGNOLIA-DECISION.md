# Can an integrated field beat both ordinary attention and the derivative at full visibility?

[Question model](MAGNOLIA.md) · [Frozen fit](MAGNOLIA-FIT.md) · [Decoder](AZALEA-DECISION.md) · [Acceptance tests](GOALS-UPDATE.md)

On the 720 fitting questions with cross-fitted word predictions, one of the eight visited regions included positive words 529 times. The three top-word decisions found a positive word 273, 271 and 256 times with direct, endpoint and integrated inputs respectively. Taking one lead word from each region and counting a success with any such word gave 366, 375 and 367. Do not select or discard a question based on these outcomes.

## Freeze the full decision

Use eight top regions and 32 conditional spans in each using the prior geometry and all three new fits. At the region level use the fitted 40/40/20 score. Test each of the two frozen conditional losses at both 0.65 and 1 times this regional logit. Also try a half mixture by mass with the earlier AZALEA **direct** exact measure using the 0.65 multiplier and no mixture. Retain the unblended measures. As direct controls, order the eight actually visited regions by original mean question log probability. Use the same new direct conditional exact spans within those regions. Compare raw mean, eight times the mean and a point mass at its largest value. None of these three gates uses a grade.

Before accessing development grades, commit all addresses for all 27 measures and the five existing solvers. Check on the first book in each split that directly computing the conditional forecasts for each fit's own regions gives the same outputs as computing on their union. At 48, 112 and 224 words use prior whole-marker-sentence protection, integer weights and up to 128 branch expansions. Keep independent maximization even where it drops earlier words. Otherwise retain all earlier source positions. On test also inspect full sentence closure and no protection for the chosen measure with the coupled solver. Include empty screens and missing references. Closed scope protects the specified cues. It cannot certify the meaning of an entire claim.

Choose one coupled **integrated** estimate by largest minimum margin in hits across the three allowances on the 480 development examples against every direct, question likelihood and tangent reader at each allowance. Break ties by largest total hits then earliest listed measure. Independently select the best coupled new direct estimate and the best coupled tangent estimate using that same rule. Seal all new addresses on the 60 evaluation books before obtaining new test grades.

## Comparisons

Keep the entire 1,800-question exploratory test. Compare the selected path with each of the following.

- The earlier 364 book methods plus all 87 AZALEA displays, including its scope diagnostics, as a conservative reference.
- Also include all new direct and question-likelihood policies. Evaluate the joint claim about integration and coupling against a stronger set that includes every new tangent alternative and every non-coupled integrated decoder, even those optimized for a single scale. Show the comparison against all remaining protected choices separately.
- Isolate the same configuration without the integral and without any new derivative. Contrast with the selected direct and tangent choices, the paired earlier protected choice, matched ordering rules, the unprotected diagnostic and complete-sentence closure. Report raw counts and separate reading cost. No end-to-end inference claim.

Recompute the strongest alternative in each of 10,000 paired bootstrap resamples of complete books. Give both pointwise and simultaneous percentile limits for the three differences and their mean as before. Also compare with the best single averaged method. Require a positive lower bound at every width and on the mean against the stronger set. Accuracy on successfully placed targets alone earns no credit. Even a positive primary result concerns exact quotation retrieval and would still require an independent answer and meaning test.
