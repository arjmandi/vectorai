# When should the system forget its first guess?

[Reason for the comparison and fit](RESCUE-FIT.md) · [Previous trial](evidence/SCOUT.md)

On 3,072 familiar design questions the address forecast using the full locator gave the correct top address on 2,770, including 5 of the 60 low-locator cases. Removing the locator gave 2,746 and 14. A point three quarters along the log-odds path gave 2,780 and 7. After a purchase the same comparison on all eight paid outcomes gave 2,835 and 20 with the locator, 2,822 and 26 without it. Preliminary design sweeps included other times and combinations of terminal scores and constraints. The choice below reflects that exploration and the earlier observation that the [design hard group](evidence/SCOUT.md) was too small to choose reliably. It precedes the new evaluation decisions. All samples have been used previously.

## Roles of the estimates

Use the proximity model for this test of the search. Use the version with individual word matches as a separate probability ablation. Examine times 0, 0.75 and 1 before purchase and after purchase. Use the same shortfall for opening and the original score plus rank premium for comparing a challenger with the incumbent during search. The purchased reply enters the search update with the specified second forecast. All probabilities in the original rule are computed as before, including the missing mass.

After deciding to stop, consider two possible final scores. One keeps the incumbent. One adds 1.5 times the log odds from the **paid classifier that cannot see the earlier locator** to each purchased score. This additional term is applied only once the search has ended. The purpose is to test reranking separately from shopping. Its coefficient is a design choice. It does not have the interpretation of independent evidence. With zero purchases retain the original cheap quotation.

## Lock before evaluation

Cross the two score choices, three starting times, three update times, two purchase rules (gain and trade), eight pairs of premiums, five rank multipliers and all 75 × 74 opening and continuation prices. Each of the 36 families has four design choices.

* **Buffer.** Minimize reads while meeting the four design differences of at least −0.006, −0.005, +0.014 and +0.050 respectively. This adds headroom to the two small groups.
* **Guard.** Use the [prior penalty](SCOUT.md) of one quarter of mean absolute changes.
* **Point.** Minimize reads with the four mean differences at least −0.01.
* **Cap.** Maximize the worst difference under one read.

Break ties by the prior design rules. Infeasible constrained choices revert to eight unchanged scores. Retain all duplicates and failures. The primary is **trade, before 0.75, after 0, final vote, buffer**. The principal one-read diagnostic uses the cap at the same model settings. At the primary's prices and multipliers, cross the 18 combinations of viewing times and final vote, holding the purchase rule fixed. Use the guard, point then cap settings for these controls if needed. Record the acquisition and answer independently and test that modifying the final vote alone leaves the acquired set and order unchanged.

## Comparison

Require all four usual evaluation differences to be at least −0.01. Report the same paired 10,000 article resamples and the mean and uncertainty checks from [SCOUT](SCOUT.md), including the work cap. Compare with its 3,708 fixed choices and all 1,800 additional fixed choices. The two new initial orders at zero and 0.75 give two more unmodified comparison scores. Allow all three initial orders with the final vote. Cross each with eight premiums, five multipliers and all nine depths. Check every prefix, including the new full reads where the voter can change the winner. Certify the minimum sample mean fixed cost under the four floors. Recompute the best unconstrained fixed F1 at equal mean cost on each paired draw.

Use the same five panels and original pooled result. After all decisions are sealed, count each step from finding the correct address to retaining it in the answer, and compare the two sets of probability forecasts on each side of the purchase. These explanatory comparisons can see all outcomes. Online actions must remain limited to the public observations and bought answers. All measured conclusions are exploratory. There is no new hardware time claim.
