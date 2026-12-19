# Can calibrated confidence buy half as many expensive reads?

**The primary failed. A simpler rule chosen on the first queue met the one-point means and the twofold count on both queues.** In the second queue, the primary scored 84.56 F1 against a floor of 85.15 at 1,535 calls. The selected conventional rule scored 85.37. The same-work fixed mixture reached 81.67. There is no strict pass on this queue. This is a count experiment on two familiar sets of 2,048 questions, each from 48 articles. It gives no service-time claim.

**Later stress test.** [Repricing on every article draw](SUNDEW.md) kept the quality and twofold price conditions together in only 80 of 10,000 resamples on queue two. The equal-work advantage stayed positive throughout.

[Question](../PANSY.md) · [Fits](../PANSY-FIT.md) · [Frozen bids and comparisons](../PANSY-RULES.md) · [Why risk and gain can disagree](../THEORY.md#995-accurate-confidence-in-the-current-answer-need-not-identify-which-question-to-read) · [Prior attempt](NECTARINE.md)

## Which information made the difference?

The compact readers first propose an address and words from eight unmarked retrievals. For queue one we fit a fractional logistic estimate of how well those words answer the question **when this address is right**. Six folds each exclude eight articles. For transfer we fit on all 48 original articles and never train on the new ones. These are familiar training queues used for previous research. All follow-ups are exploratory.

The first queue selected index 4796 from 6,024 alternatives. It used the 87 score features, no word features, an ordinary ridge fit without a prior offset and the original expensive reader. Its initial priority is 1.5 times the estimated missing overlap, floored before scaling. The proposed alternative multiplied the forecast by the address mass, priced the other seven sources, and used a correction to the original estimate. Later bids, candidate locations, available answers and the rule for returning one of them were unchanged. The two queues' initial priorities were sealed before grading either one. The prior bids agreed within 9 × 10⁻¹⁶ before restoring their exact bits.

On 1,880 correctly located proposals in the second queue, the selected score reduced squared prediction error from 0.12465 to 0.09320, a reduction of 0.03145 [0.02476, 0.03833]. It also beat agreement at 0.13213 and the fitted constant at 0.13475. Log loss fell from 0.53016 to 0.44556. The primary also predicted better than the raw confidence, reducing squared error to 0.09800. Its decisions nevertheless earned less F1. The forecasts were checked in batches and individually on five rows per fit. Maximum difference was under 3 × 10⁻¹⁶.

## Two thresholds and the actual counts

| Policy | Calls | Answer F1 | Source | Low search F1 | Low locator F1 | One-point means |
|---|---:|---:|---:|---:|---:|---|
| First, eight each | 16,384 | 86.65 | 91.85 | 67.13 | 67.20 | Reference |
| First, primary | 1,535 | 85.79 | 92.33 | 85.47 | 66.54 | Pass |
| First, selected | 1,535 | 86.50 | 92.48 | 83.18 | 66.54 | Pass |
| Second, eight each | 16,384 | 86.15 | 92.24 | 59.29 | 51.72 | Reference |
| Second, primary | 1,535 | 84.56 | 92.19 | 62.60 | 51.32 | Miss |
| Second, previous raw | 1,535 | 84.91 | 91.94 | 60.00 | 47.62 | Miss |
| Second, previous disagreement | 1,535 | 84.84 | 91.85 | 60.00 | 47.62 | Miss |
| Second, selected | 1,535 | **85.37** | **92.24** | **62.60** | **51.32** | Pass |
| Second, same selection | 1,504 | 85.31 | 92.24 | 62.60 | 51.32 | Pass |
| Second, same selection | 1,472 | 85.19 | 92.29 | 62.60 | 51.32 | Pass |
| Second, selected for strict quality | 1,775 | 85.43 | 91.89 | 64.78 | 55.03 | Strict miss |

On the second queue the chosen policy opened 1,354 questions. Of all 2,048 questions, 694 used the unpaid proposal, 1,183 received one read, 161 two and 10 three. The first call price made 181 repeat purchases possible. At 1,535 calls the three passing rows among the 54 reported refer to **one distinct rule**. It was chosen overall, among conventional alternatives and within the original-reader route for one-point quality. These are not independent replications.

The 131,316 fixed choices reproduce the exact [first](../results/mint_tune_costs.csv) and [second](../results/mint_check_costs.csv) price tables. Their cheapest one-point mixtures cost 1.55876 and 1.49970 reads per question. Dividing by 1,535/2,048 gives 2.080× and 2.00090×. The smaller second-queue allowances give 2.042× and 2.087× on the same definition. At 1,472 the answer margin above the floor is just 0.042 points. Neither cheaper bills nor larger margins against eight expensive reads can replace the comparison with the cheapest qualified mixture.

## How uncertain is the lead?

At 1,535 calls on queue two the paired gain against a reselected mixture of fixed policies was **+3.70 F1 [2.65, 4.12]**, after +4.12 [3.22, 4.75] on the fitting queue. Against randomly assigning the same depths the gain on queue two was +5.50 [4.64, 6.26]. Against shuffled openings it was +4.01 [2.87, 4.91]. Against the older adaptive raw rule the gain was only +0.46 [−0.06, 1.00]. At 1,472 the same-work mixture gain was +3.99 [2.88, 4.39]. Each draw reruns the allocator, preserving the call fraction with integer rounding. The fixed panel is reselected for equal work in 10,000 paired article resamples. The twofold **price ratio** above uses the original queues.

Against eight calls at 1,535 the second queue's answer change was −0.78 [−1.86, 0.19], source 0.00 [−1.03, 1.12], low search +3.31 [−6.68, 11.50] on 77 questions and low locator −0.39 [−19.68, 15.92] on 27. All four means clear the one-point requirement. The intervals allow meaningful harm. We have no evidence of a twofold wall-clock improvement, strict preservation or robust safety on new hard cases. Calibration, the compact proposal, the upstream searches, the sequential decisions and the final verified words must all be charged in a separate live run.

[First scores](../results/pansy_tune_scores.csv) · [Transfer scores](../results/pansy_check_scores.csv) · [Calibration](../results/pansy_check_calibration.csv) · [Paired comparisons](../results/pansy_check_paired.csv) · [Purchases](../results/pansy_check_allocation.csv) · [Implementation](../src/pansy_grade.py) · [Rebuild](../REPRODUCE.md#nx-test-the-price-of-accepting-the-compact-answer)
