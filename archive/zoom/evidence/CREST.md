# Can we reach twice the speed just by stopping sooner?

**The current forecast cannot halve the arithmetic at close agreement, even with the answers in advance.** With at most 15 differences in 1,552 questions and the current limit on early exits, its best possible ratio is **1.526×**. Abolishing the limit gives **1.870×**. Allowing an ideal selector to switch between all seven forecasts then raises that upper bound to **2.113×**. It still has to know which answer will turn out right.

[86-story experiment](HORIZON.md) · [Question and limits](../CREST.md) · [Proof](../THEORY.md#777-the-most-an-ideal-stopping-decision-can-save) · [Numeric replay](../experiments/crest_replay.py) · [Rebuild](../REPRODUCE.md#ip-price-perfect-stopping-information)

## A bound that gives the reader every advantage

Take the measured 36-layer question reader as the baseline. Its work is 740,660,015,202,304 dense multiply-adds, including its normal output projection. Count every new word up to the chosen depth. Give the candidate all output projections, routing, foresight and future scores for free. Let it choose the cheapest available layer that would give the final model answer. It can always run the full 36 layers. This gives a lower bound on work and an upper bound on the possible arithmetic ratio. Network time, writing and device parallelism are outside this calculation.

An example shows why knowing the right answer matters. Suppose a reader predicts B, A and C at successive depths. The full answer will eventually be B. The oracle can take B immediately. The actual reader might have little reason to trust it. Treating every early match this way makes the limit unusually favorable.

| Allowed decisions | Existing cap, at most 15 changes | No cap, exact match | No cap, at most 15 changes | Fewest changes to reach 2× without cap |
|---|---:|---:|---:|---:|
| Untrained scores | 1.401× | 1.568× | 1.593× | 384 |
| Score history | 1.453× | 1.637× | 1.663× | 292 |
| Current state | 1.525× | 1.839× | 1.867× | 118 |
| Current state plus residual | 1.527× | 1.841× | 1.870× | **117** |
| Pair of states | 1.497× | 1.813× | 1.841× | 140 |
| State and change, primary | 1.526× | 1.842× | 1.870× | **118** |
| State and change, direct | 1.523× | 1.836× | 1.864× | 121 |
| Switch freely among all seven | 1.627× | **2.080×** | **2.113×** | **0** |
| Always know the final answer at layer 12 | 1.785× | 3.002× | 3.002× | 0 |

For 15 mismatches the question is what fits on this **particular** evaluation. The [calibration theorem](../THEORY.md#589-charge-the-held-out-story-for-actual-early-exits) concerns an expected disagreement on a random story and question under additional assumptions. It gives no promise of 15 or fewer changes in this specific set.

## Which constraint binds?

With 59 calibration stories at 1% risk, the present policy can stop on at most 60% of the questions per book, rounded down. On this collection that permits 893 early exits. We even set the price of every wrong calibration proposal to zero. The current charge still prevents a twofold arithmetic gain **even when a perfect answer is always waiting at layer 12**. Giving everyone another chance to stop at the very same depths cannot evade that limit.

Under the same budget formula, at least 69 calibration stories would be needed before the count restriction alone could permit a twofold gain for the imaginary perfect predictor. With the seven actual forecasts and a selector that knows the final answers, this arithmetic threshold becomes **89** stories allowing 15 changes or **94** requiring no changes. These are counts in a hypothetical relaxation, with the forecasts held fixed. More calibration data in practice may also increase the charge for earlier mistakes.

The primary prediction at layer 12 coincided with the final answer on 546 questions. At layer 16 it gave just eight additional first matches. By 24 the number of questions with at least one match was 1,336. Across all seven predictors the corresponding numbers were 808, 15 additional and 1,418. The value in the enlarged menu is the chance to identify the right early letter. It is not a guarantee of how well a selector can identify it.

[Complete comparison](../results/crest_summary.csv) · [Calibration count sweep](../results/crest_calibration.csv) · [Earliest available answers](../results/crest_depths.csv)

## Would the conclusion change for human answers?

Yes. Drop every requirement to agree with the teacher. Keep no fewer than 1,047 right overall and 534 right on difficult questions, each within one percentage point of the native reader. Now give the selector the human answer key and remove the cap. The primary proposal's bound is **2.258×**. With the seven choices together it is **2.731×**. Requiring at least the native counts on both groups gives 2.240× and 2.712× respectively.

For the relaxed human targets the seven-method oracle could already select 797 correct at the first opportunity. It could then buy just 250 improvements. Picking the 82 cheapest required difficult corrections first and then the 168 cheapest remaining improvements gave 1,047 correct overall, including 570 difficult. It had access to the answer key. Neither the 797 early choices nor the later improvement costs would be visible at a live decision. The [measured adaptive service](HORIZON.md#when-can-the-reader-stop) saved about one tenth of the arithmetic.

[Grades in hindsight](../results/crest_grades.csv) · [Why the two quotas suffice](../THEORY.md#779-the-most-favorable-selector-for-human-accuracy)

## Why the calculation is exact

Starting with zero permitted errors, keep the correct early choices that save the most. One more error allowance can be used to stop even sooner on one of them. It can also let a different question take the place of the least valuable one. [The exchange proof](../THEORY.md#778-how-to-spend-one-more-allowed-mistake) shows that the better of these two gains is optimal. The incremental saving never increases. This makes it possible to sort all of the books' gains together.

We reproduced all **86,912** individual early choices under both batched and sequential evaluation and checked the corresponding agreement and grade totals for every book against the archived fixed readers. The optimizer agreed exactly with a separate dynamic program on all 5,946 distinct book, family and cap combinations used. A public replay reconstructed **22,023** budget points from numerical marginals. Original labels, trajectories and individual forecasts remain private. All conclusions condition on these forecasts and this arithmetic model. Earlier observations or a different model could change them.

[Checks](../results/crest_checks.csv) · [Anonymous marginals](../results/crest_books.csv) · [All budgets](../results/crest_frontier.csv) · [Implementation](../src/crest.py)
