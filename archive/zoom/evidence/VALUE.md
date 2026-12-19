# Can we tell how much a new observation will help?

**We can compute this exactly for a fitted model of the world. The question is whether its forecasts are good enough to act on.** In a 10,570-question SQuAD experiment, the calculation improved answer F1 by 1.22 points over the best mixture of fixed plans at the same verification budget. It lost 0.78 points against a previous adaptive method. The more accurate calculation seldom changed which source supplied the answer.

[Question](../VALUE.md) · [Observation model](../VALUE-FIT.md) · [Selection](../VALUE-CHOICE.md) · [Controls for difficult cases](../VALUE-RISK.md) · [Second look](../RETURN.md)

## 1. A problem with over two billion replies reduces to 120 numbers

One of eight passages might hold the answer. There is also a chance it lies outside them. A small reader proposes a span at each location. A more expensive reviewer may correct it. Each reviewer response falls into one of 15 categories. The decision maker can keep its initial answer even after buying a review.

The [derivation](../THEORY.md#149-an-exact-finite-expected-maximum-and-the-value-of-waiting) uses a common reference distribution in which all checks behave as if they were off target. Reweighting the correct passage cancels the normalizer of the posterior. With conditional independence in the fitted model, the remaining problem is to calculate the expected maximum of eight independent strengths. For each threshold $t$, one minus the product of their cumulative probabilities gives the chance the maximum exceeds $t$. Integrating that function beyond the best unreviewed score gives the expected gain over that floor.

There are $15^8=2,562,890,625$ possible replies. The integral has **at most 120 jump locations** plus the floor. An additional free observation can never hurt the optimal decision within the model. Two observations can be useful together even when neither would be purchased alone. These statements have [enumeration checks and counterexamples](../tests/test_offer.py). On the actual questions [review residuals](../results/value_test_residual.csv) were still correlated. For example, the first two strong-response indicators at the shortest width had residual correlation 0.087 over the full panel.

## 2. Buying verifications

A planner sees the initial predictions, with 137 actions per question including an option to spend nothing. It shares a limit of 96 verifier input tokens per request on average within each independent group of at most 128. All methods below use the same eight possible addresses. The first row is a retrospective reference that can fractionally mix fixed actions across the population, optimized separately per column. The last row is a more expensive quality reference.

| Choice | Answer F1 | Correct location |
|---|---:|---:|
| Best fixed mixture at matched price | 81.28 | 88.71% |
| Predict the gain with boosted trees | 82.16 | 88.77% |
| Sum separate predicted gains | 82.42 | 88.95% |
| Exact integral, retain the first answer if preferred | **82.50** | **89.04%** |
| Require a verified answer after buying checks | 82.70 | 89.21% |
| Previous two-stage forecast | 83.28 | 89.45% |
| Check all eight at full length | 83.44 | 88.23% |

[Whole panel](../results/value_test_grades.csv) · [Matched competitors](../results/value_test_diff.csv) · [Fixed mixtures](../results/value_test_frontier.csv)

The F1 difference from the fixed frontier was +1.22 points [0.83, 1.57]. Over adding separate gains it was only +0.08 [−0.07, +0.23]. The two-stage deficit was 0.78 [0.36, 1.19]. The full reader deficit was 0.94 [0.26, 1.56]. In 153 cases where the right passage appeared after the first three by combined initial score, the integral yielded just **15.09 F1**. The aggregate score concealed the error. [Additional runs](../results/protect_test_grades.csv) varied the price attached to such risks without giving the buyer the true location.

## 3. What did resolution buy?

We can put the numerical grid where the possible rewards change. At each threshold, add the probabilities of individual strengths exceeding it. Use the integral of this sum as the horizontal coordinate. The transformed integrand is monotone and bounded. The [error bound](../THEORY.md#150-a-numerical-resolution-with-a-bound-independent-of-the-largest-likelihood-ratio) is independent of the largest individual likelihood ratio.

[With the same predictions](../results/value_grid_summary.csv), count changes relative to the exact calculation. The second count uses the returned address and review width. It is possible to change what an algorithm buys without changing what wins.

| Intervals per plan | Plain grid, plans changed | New grid, plans changed | Plain grid, output changes | New grid, output changes |
|---:|---:|---:|---:|---:|
| 1 | 8,708 | 1,771 | 8,224 | 1,172 |
| 16 | 4,712 | 296 | 4,132 | 204 |
| 256 | 878 | 9 | 766 | 6 |
| 1,024 | 326 | 4 | 280 | **0** |

The finest setting represents **1,482,844,160 intervals** across 1,448,090 plans. The implementation uses the jumps to evaluate sums efficiently. Once the jumps were available, [direct integration](../results/value_grid_times.csv) took 0.38 seconds and preparing the grid study took 0.79. Neither measures the neural verifier's service time. Changing numerical coordinates can help enormously if a grid is required. Here direct integration is the stronger engineering choice.

## 4. Did acting on the first observation help?

For the [matched experiment](../RETURN-CONTROL.md) keep the first 112-token allocation, ordering and answer rule fixed. Change only how the rest of the 192-token allowance is bid. The blind bidder cannot see the first response when buying more verification. The final reader always gets the purchased answers.

| Bidder | Overall F1 | Late source F1, 440 | Hard source F1, 153 | Shifted set F1, 3,000 |
|---|---:|---:|---:|---:|
| Blind | 83.84 | 64.39 | 31.89 | 24.25 |
| Sees category | 83.77 | 63.22 | 31.50 | 24.02 |
| Sees first measurement | 83.81 | 63.59 | 31.51 | 24.05 |
| Calibrated first measurement | 83.81 | 63.16 | 34.87 | 24.08 |

The late group uses retrieval rank alone. It can overlap the hard group. Allowing a calibrated response gained 2.98 F1 points on the hard group with a paired interval of [−2.45, +8.73]. Under the fitted law and a common price, knowing the first category before choosing had positive expected value on 47.70% of questions. Its mean predicted net benefit was 0.0273 utility units. There is no contradiction. The theorem concerns the fitted law and a fixed price. The real decision faces forecast errors, a hard batch budget and a different score.

[Calculations](../results/return_control_test_tower.csv) · [Ordinary](../results/return_control_test.csv) · [Paired uncertainty](../results/return_control_test_diff.csv) · [Shifted](../results/return_control_adv.csv) · [Keeping and reopening an earlier source](RECOVERY.md)

These are exploratory replays on previously used questions. They charge token counts. For the physical cost of reading, including setup and queues, see the [service](SERVICE.md) and [sampling study](SURVEY.md).
