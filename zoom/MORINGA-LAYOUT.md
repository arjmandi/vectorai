# Can coupled optimization change what a reader sees?

[Question](MORINGA.md) · [Solver and controls](MORINGA-SOLVE.md) · [Pilot](MORINGA-PILOT.md) · [KAPOK selection](results/kapok_selection.csv)

Exploratory application. The pilot chose 17 sweeps by its specified rule. Use the same frozen KAPOK nomination at all widths and the same immutable unmarked article, showing actual word positions. Use the eight selected objective families from the 887 selection questions. Use no new training. Normalize the chosen logits conditionally on the nonempty bank at temperature one. Retain the probability of the outside alternative separately. Use the largest-remainder integer mass allocation. Record the numerical difference from the real-valued conditional distribution.

## Comparisons

For each of the eight selected readers keep three excerpts maximum, the wider sentence guard and the best answer pin when feasible at 48 words. For the primary `complete` score also add the unpinned rule, the one-excerpt rule, and the earlier cue guard. For `page` and `identity` add the earlier cue guard too. Keep all conditions, even when they collapse to the same decision.

Use these procedures for each condition.

* Optimize the separate whole-component charges at the first response. Include all five fixed ordering and filling decisions as direct policies, the best nested path from them and the three independent screens.
* Couple allocations across later screens. Record the best actual nested result after 5, 9 and 17 sweeps and the first one with a total remaining bound gap at most 0.001, using 17 if the tolerance is never reached. Use the 17-sweep result in the primary condition as the **primary**. Retain the best independent screen per width among all returned independent and feasible trials including the five initial fixed policies for the available selector. Favor the earliest option on ties. Treat that rule as an additional direct relaxed control.
* Repeat the first-response menu with atomic endpoint charges and the contiguous hull reward. Keep all five fixed paths, the best actual nested result and the independent choice in each case.
* On the primary condition add the within-width-only and cyclic controls with 17 sweeps and the same checkpoints, tolerance and independent choices. Compare equal outer iterations. Record the actual number of calls and measured times to expose remaining implementation differences. Do not equate equal sweeps with equal compute. The tolerance comparison is a count replay from the full trace.

The broadest direct comparison includes the 2,046 older direct policies, all new independent displays, all single-response layouts and all new alternative readers and allocation controls. Keep the 1,243 earlier matched direct alternatives and add the wider-guard nested direct policies. Exclude only the coupled repeated nested choices for the `complete` law from these direct sets. Also compare to every other policy including alternative stops. Other matched comparisons include the selected `page` model with identical allocation, the first response alone, the best same-observation endpoint, hull and within-screen alternative, the cyclic control and the one-run restriction.

## Outcomes and integrity

Recreate every ungraded layout before consulting references. Independently validate original word identities, nonoverlap, guard closure, budgets, immutable physical answer pins, retained positions and actual full component values. Check integer scores and bounds, including pages with no feasible pin. Compare conditional predicted utility separately from literal human answer visibility. Using the fixed posterior emission threshold, measure what answer actually reached the display and what supporting context appeared. Do not present visible source words alone as the requested semantic guarantee. Reselect the best direct comparison at each width for each of 10,000 normalized-title draws. Require the paired lower limits to clear zero at all three widths and the mean, including simultaneous intervals. Report both prior overlap groups, full denominator and separate support measures. Keep timings for the numerical application separate from any 10,000-request cost argument.
