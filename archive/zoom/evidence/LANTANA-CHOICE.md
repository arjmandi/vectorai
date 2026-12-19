# Can we tell when the reader needs two sentences together?

[Plan](../LANTANA.md) · [Reading](../LANTANA-READ.md) · [Exact calculation](../LANTANA-FIELD.md) · [Frozen choices](../results/lantana_choice.csv) · [Evaluation contract](../LANTANA-GRADE.md)

**The full calculation found measurable interactions, but its predictions trailed a direct summary on development.** Remove each possible combination of sentences from the actual displayed evidence. Ask the same grouped reader the same question about each version. The marginal effect of one sentence can change as the other sentences are restored. We aggregate that effect over all probabilities of retaining each of the others.

## How many edit groups had every answer right?

The 1,110 development requests form 328 groups. For each of five folds, withhold all related passages, fit on the rest and predict the withheld questions. Select one setting across all three widths using the [fixed decision rule](../LANTANA-FIT.md). These are descriptive selection outcomes. The 7,240 comparison requests are separate.

| Information given to the final predictor | 48 | 112 | 224 | Correct answers across all 3,330 views |
|---|---:|---:|---:|---:|
| One earlier stream plus selected direct features | 117 | 141 | 142 | 2,315 |
| One stream plus integral and variation | 118 | 137 | 145 | 2,330 |
| Eleven earlier streams | 128 | 146 | 147 | 2,377 |
| Eleven plus selected direct subset summary | **133** | 146 | 149 | 2,371 |
| Eleven plus signed integral only | 130 | **148** | 149 | **2,396** |
| **Eleven plus full integral and variation, primary** | **128** | **144** | **149** | **2,366** |
| Eleven plus the short version, independently fit | 127 | 144 | 147 | 2,366 |
| Same primary weights applied to the short version | 128 | 144 | 148 | 2,366 |

The best of 300 direct choices at each width had 133, 150 and 151 complete groups. The primary uses the original selection across all three widths. We retain all [420 outcomes](../results/lantana_dev_scores.csv). In the [2,100 fits](../results/lantana_dev_fits.csv), two instances of `many_together_joint_0.1` hit 300 iterations, in folds zero and one. Their recorded final parameters and predictions remain. Neither selected method uses those fits.

## What did the extra reads measure?

The [11 recorded blocks](../results/lantana_dev_read.csv) include 84,304 distinct within-request readings, 10,675,636 tokens and 11,429,504 padded positions. All 4,440 original scores, including the empty display, matched. Regenerating the blocks in a second process reproduced the numerical arrays. The first inference pass took 1,409 seconds with other work running. We cannot use that as an isolated service comparison.

A shorter calculation uses only each sentence alone, each single omission, everything and nothing. [Both versions](../results/lantana_dev_errors.csv) accounted for the overall change from no evidence to full evidence at an absolute discrepancy below $3\times10^{-15}$. Yet at least one signed sentence integral differed by more than $10^{-10}$ on 26, 707 and 818 requests at the respective widths. The largest absolute difference at 224 words was 0.704 across the six score coordinates. Matching the total change therefore leaves substantial uncertainty about its allocation to sentences.

The short version's final row uses the same fitted parameters as the primary. A difference of one in the total group count need not imply agreement on every individual question. A service would still have to pay for all other predictor inputs and every original, added or repeated model call.
