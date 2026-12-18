# Can we recover the missing answers just by widening a quotation?

**The leading proposal is usually in the wrong place.** Among 7,830 original full articles, the 48-word display missed 991 complete answers that would fit with its guard. Even with the human answers in hand, enlarging the field’s first proposal could fill only 34 of those gaps. Allowing an alternative proposal from any of the selected passages increased that upper limit to 596. At 224 words the corresponding limits were 147 and 620. Improving the choice of evidence has more potential than increasing the radius around an early decision.

[Diagnostic plan](../SORREL-LIMITS.md) · [Exact bound](../THEORY.md#967-exact-limits-on-enlarging-one-proposed-answer) · [Original display](FENNEL.md) · [Follow-up](../SORREL.md)

## Where a complete answer can fit

The original test has 3,340 literal targets and 7,830 requests. For each eligible annotation close its required source words under the same wide guard. Bridge the cheapest gaps if more than three runs remain. Credit one complete alternative. For the parent and neural crop rows the cited words must originate inside one of those regions. Protecting the answer may extend the display outside that region. A display can also land on the answer accidentally when filling unused space.

| Opportunity on the original reader | 48 | 112 | 224 |
|---|---:|---:|---:|
| Any legal placement, narrow guard | 3,084 | 3,166 | 3,251 |
| Any legal placement, wide guard | 2,914 | 3,058 | 3,191 |
| Complete detected sentences only | 2,093 | 2,719 | 3,069 |
| Wide guard, target in selected parent | 2,815 | 2,957 | 3,092 |
| Wide guard, target in actual neural input | 2,705 | 2,839 | 2,973 |
| Proposed exactly and affordable with wide guard | 1,857 | 1,947 | 2,057 |
| Best wide-guard placement per question in original menu | 2,374 | 2,684 | 2,923 |
| Best of all 136 per question, including narrow guard | 2,493 | 2,769 | 2,971 |
| Fixed original nested display | 1,923 | 2,173 | 2,431 |

The first selection check caught an invalid inequality. A narrow guard can spend words to cover answers disallowed by a wider guard. The [correction](../SORREL-GUARD.md) keeps both unions and checks each against its own admissible ceiling. A guard rule only protects the negation markers it actually recognizes. This experiment supplies no human judgment of semantic fidelity.

## What extra opportunity remains after the original successes?

Keep every original success for free. On a miss, an oracle may choose a new interval. Symmetrically enlarge a candidate, clip to the page and close it under the guard. Permit even a different radius on every example. Count newly achievable complete human answers among **all** requests. The rows overlap.

| Permitted repair | 48 | 112 | 224 |
|---|---:|---:|---:|
| Any legal choice under the wide guard | 991 | 885 | 760 |
| Any legal choice with the answer inside an actual neural input | 784 | 669 | 557 |
| Another of the existing wide-guard views | 451 | 511 | 492 |
| Enlarge the unthresholded field's short proposal | 34 | 91 | 147 |
| Enlarge any proposal from the leading direct crop | 116 | 160 | 203 |
| Keep one of all proposed hulls, with guard alone | 425 | 427 | 412 |
| Enlarge any hull by at most 12 words per side | 556 | 510 | 457 |
| Enlarge any hull within the allowance | 596 | 662 | 620 |

The last row represents potential coverage increments of 7.61 [7.03, 8.21], 8.45 [7.84, 9.08] and 7.92 [7.32, 8.53] points over the fixed display, using 10,000 paired normalized-title draws. The leading field proposal alone has corresponding bounds of 0.43 [0.29, 0.59], 1.16 [0.92, 1.41] and 1.88 [1.57, 2.20]. Enlarging a single proposal can reach outside its crop, so its ceiling need not be smaller than the crop-only ceiling. These bounds grant the human labels and do not enforce a common nested path across the three new screens.

## A problem with the probabilities

Across 807,572 proposals the estimated probability of an exact answer exceeded that of containing the answer on 20,263 occasions. Estimated containment exceeded its parent's estimated containment on 39,056 occasions. The first inconsistency exceeded five points on at least one proposal on 1,289 pages. The second did so on 604. In total 6,305 pages had two or more overlapping input regions, though only 1,249 had overlap on the leading containment estimate. Regions with overlap held 23.13% of the sum of those estimates.

This motivates a distribution over shared article coordinates, tested against equally informed direct fits. Enforcing consistency is not itself evidence that a display improves.

[Selection counts](../results/sorrel_original_val_contributions.csv) · [All panels and intervals](../results/sorrel_original_eval_contributions.csv) · [Inconsistencies](../results/sorrel_original_eval_consistency.csv) · [Anonymous title counts](../results/sorrel_original_eval_groups.npz)
