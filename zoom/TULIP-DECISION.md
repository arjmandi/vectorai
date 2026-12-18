# Freeze what each profile is allowed to show

[Registration](TULIP.md) · [Estimation](TULIP-FIT.md) · [Previous display](MAGNOLIA-DECISION.md) · [Goal definitions](GOALS-UPDATE.md)

No new regional or interval fits, development grades or evaluation grades have been examined. The same 16 development and 60 evaluation books are familiar from previous experiments. All follow-ups are exploratory.

## Forecasts

Use the seven fitted configurations whole, raw16, raw8, slope16, slope8, pulse16 and pulse8. Add three more by applying the frozen raw8, slope8 and pulse8 fits to the coarser observation schedule (thinraw, thinslope and thinpulse). Pulse uses the identical regional forecast as slope. Erase all unpurchased scores to missing values **before** computing each schedule, and compare the resulting curves with the uncensored calculation. Verify on the first book in each split that each independently generated conditional forecast agrees exactly with its own entries among the union of proposed regions. Do not select any of the response positions with the target text.

For each of those ten forecasts give the regional logits weight 0.65 or 1.0, use the common conditional probability of an exact phrase and the same 32 spans per region. Also test each with a 50% mixture by probability mass with the earlier selected MAGNOLIA integral forecast at weight 1.0. That calculation requires the earlier paid reads as well, even though its outputs are already available offline. Include the following three uncalibrated controls using only whole-passage relevance margins on the eight already visited regions and their conditional whole-model spans. Give this margin a weight of 0.5 or 1.0, or assign all regional mass to its maximum. Keep all 43 candidates and all five placement solvers per candidate.

## Decision rule

Keep the same 48, 112 and 224 word budgets, integer masses, 128-expansion bound, cue sentence protection and exact positions. The independent alternative can discard earlier words. Otherwise retain all source positions across widths. Freeze all positions before each grading step. Check that the selected policy contains all earlier words and preserves complete protected marker sentences. Include complete sentence closure and no guard as two extra diagnostics on test. Report wider cue damage, empty exposures and quotation losses. A lexical guard alone does not establish semantic scope.

On all 480 development questions choose one coupled pulse policy, including the thin version, maximizing its worst difference in complete quotation counts from the strongest new non-pulse alternative at each width (including independent choices). Break ties by largest total count then the listed order, increasing weight then increasing blend within each family. Use the same rule to freeze a coupled raw, slope and whole policy. Keep the uncalibrated controls in the comparison. Commit those choices and every new test exposure before grading. Use all 1,800 test questions, including missing quotes, in the denominator.

## Strength of evidence

Use 10,000 paired whole-book draws, reselecting the best reference for each level on each draw. Include older GUTEN through MAGNOLIA and GARDENIA policies and all new raw, slope, whole and uncalibrated alternatives. Also report the strongest remaining method at each allowance including other pulse options, and a conservative version including unprotected diagnostics. Report the mean of the three maxima and the strongest single average separately. Require positive lower endpoints of paired 95% intervals at each width. Check simultaneous limits across the three widths and the mean. Show all matched direct controls, separately selected readers, the same mixture with different grids and the change from removing or strengthening protection. Compare full and thin at identical settings, separating the effects of fitting and acquisition. Bound the evidence claim to quotation location. Neither answer improvements, exactly preserved meaning nor an end-to-end timing win follows from this comparison.
