# Can we improve a quotation without ever taking away a possible hit?

[Development problem](evidence/ACACIA-DECISION.md) · [Inventory](ACACIA-INPUTS.md) · [Prior choices](ACACIA-DECISION.md) · [Acceptance tests](GOALS-UPDATE.md)

**Exploratory plan before the new comparisons.** Correcting an average probability reduced the error of every development question but lost six quotes on the first screen. Ask a separate decision question. For one question, can we return a different nested triple which preserves the visibility of *every possible target string* visible in a reference-free starting triple? This is a guarantee relative to that starting policy. It does not imply a positive gain, nor preservation of meaning.

## Freeze the inputs and the interventions

Use the same menus of unique displayed word sets, the same source guard, the [sealed probabilities](ACACIA-FORECAST.md) and the [sealed joint decisions](ACACIA-DECISION.md). Make no new fit and never use a question's reference to choose the starting display. The first anchor is the uncorrected coupled winner from the twelve development models. Also examine the last certified joint choices, ridge 0.1 forward, the 64-tree joint choices, the [two development choices for the transport model](results/mimosa_decision.csv) and the [sentence copy reader](results/sycamore_choice.csv). All seven paths are nested.

For each anchor, compute two exact restrictions at each level.

1. Preserve every physical word of that anchor at that level.
2. Preserve every nonblank contiguous lowercased substring visible in at least one continuous source piece of that anchor at that level. Use the complete inventory of memberships and independently verify this condition by containment of the original strings.

Both rules also require retaining the **actual words of the new path** at every expansion. For each condition record the number of triples, the available displays on some triple, and the number of strictly better displays by literal coverage. Report feasible extensions for an independent copy of the winning uncorrected forecast, for all 43 direct choices of the preceding decision and for the union of **all 1,200** original proposals. These three diagnostic requests can be impossible. Do not silently relax the requirement or change the denominator.

## Choose a path without marks

Among valid paths maximize the sum of forecast scores at the three levels using the final certified probabilities. Prefer greater total number of covered possible hit patterns and then lexicographically earlier word coordinates. Also reverse these priorities to maximize literal-pattern coverage as a diagnostic. All pattern counts give one vote per distinct *membership vector*. No assumption that these counts estimate human question probabilities is justified. The primary is the literal rule, the uncorrected coupled anchor and scores first. Compare with the same optimizer without an anchor, as well as both unconstrained decisions from the preceding study. Validate each algorithm by exhaustive enumeration of small menus, including duplicated text and forced paths.

## Open marks after freezing

Verify the selected displays and grade them independently by source address and character search. For each policy and each width, any lost hit relative to its protected anchor invalidates the run. Separately compute the exact maximum number of additional literal hits at each width with the answer key under the same restriction, keeping every question. These three maxima need not all be achieved by the chosen policy. Count 480 development and 1,800 comparison questions including missing targets. Use 10,000 paired book resamples and the same per-draw reselection, four-endpoint check and protected earlier pool as the preceding comparison. Test the primary against its own anchor, the unrestricted policies, the registered direct pool and all other policies. Report every alternative as exploratory. Reusing an earlier result without recalculation is never a service timing.
