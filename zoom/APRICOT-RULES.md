# Freeze the reference policies and the next-test calculation

[Reason](APRICOT.md) · [Earlier scores](evidence/MINT.md) · [Original next-address calculation](src/lychee.py)

## Decisions

Hold all four previous routes fixed within a question. Use the same initial source prior (blend 75), previous calibrated rich and weak one-purchase predictions and the same pre-purchase compact offer. Return entry 914 from MINT or the original incumbent. Include both alternatives on every route, even in the forced-depth comparison. Entry 914 was selected on the first queue. The original full-reader route with entry 914 is the primary here. Keep the 131,316-entry comparison with the same requirement to match the four scores.

Compute optimistic value with search and locator premiums $(u,v)$ in $(0,0),(2,8),(2,32),(4,64)$. An address gets factor $1+uI_s+vI_l$ for search and locator tail indicators. Independently of premium, vary conditional masses by using only the prior, the rich forecast, the weak forecast, or the 75:25 log odds combination at half or full strength. In the half case use the geometric mean of the updated mass and the prior. Do not apply a separate source bonus to the perfect test. If the incumbent is the compact answer, subtract from the value of its own unpaid address the lower conditional overlap of the two compact forecasts. Other sources get no word credit. Paid incumbents' locations are ineligible.

Take the new address alone or the best optimistic average conditional on taking it first. Allow the initial bid to retain its old protection against disagreement with the weak model, use this new initial bid, or take the larger of the two. For subsequent tests multiply the computed value by scale 0.25, 0.5, 1 or 2 and decay per further test by 0.25, 0.5 or 1. Compare either the fresh value alone, or the larger of it and the earlier nonnegative follow-up bid before scaling and decay. Use a minimum opening offer of $10^{-12}$. Never exclude the previous offers, which are kept as separate controls at precisely the same allowance.

The primary uses $(2,32)$, full blended odds updates, the package bound, larger opening, fresh follow-ups, unit scale and decay 0.5. Compare single changes to premiums, conditional updates, package size, opening, use of previous follow-up, route, return action, scale and decay. Preserve the earlier allocation under each route and both return rules.

## Selection and grading

Set the primary budget to 47 calls per 64 questions. Include 44 and 46 as cheaper budgets, 52 as the earlier tolerance reference, 55 as a strict sensitivity check. On the first queue only, choose a recipe at the primary budget for each route and overall, once at each tolerance. Minimize the maximum positive violation of the four floors. Break ties by higher answer F1 then earlier enumeration. Carry all primary, overall and earlier allocation comparisons to every allowance, without further tuning on either queue. Require the exact 2× test on unrounded costs. Evaluate all levels by repeating earlier replicated-queue and fixed-policy tests. No transfer or clock claim from the development queues.
