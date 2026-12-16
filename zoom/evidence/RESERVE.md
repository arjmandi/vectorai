# Can we guarantee a route to the last answer?

**The correction worked at zero price. It was still too expensive at a price that preserved quality.** The log-price model always allowed the reader to reach the final answer when further observations were free. The chosen rule used 5.52 of eight reads, down from the earlier fallback of eight. At a budget near one read it lost more than thirty F1 points on the hard cases.

[Protocol](../RESERVE.md) · [Earlier stopping study](SNELL.md) · [Balance law](../THEORY.md#671-a-balance-law-for-the-recoverable-deficit) · [Two losses](../THEORY.md#672-two-convex-fits-to-the-same-threshold-with-different-noisy-labels) · [Residuals](../THEORY.md#673-measuring-residuals-at-zero-and-at-the-fitted-price) · [Reproduce](../REPRODUCE.md#ha-balance-the-benefits-and-costs-of-remaining-actions)

## The same mathematical answer from a different observation

If the reward is minus the weighted loss relative to the final answer, buying every remaining observation is guaranteed to cancel this loss. At a given history the value of continuing for free is the expected deficit of the current answer. As the price rises, the rate at which this opportunity loses value is the expected number of observations we would still buy after forcing the next step. Integrate that expected work until it covers the current deficit. This is the break-even price.

We derived a training loss for this equation directly. A second fit predicts the logarithm of the price, which guarantees a positive threshold. It adds 0.0001 to the deficit target. With exact future forecasts and unit charges the perturbation can move the ideal threshold by at most 0.0001. That bound does not cover the error of fitting a model.

The two original, unsmoothed conditional equations agree on exact finite trees. Approximation can change them in opposite directions. Suppose the only gain is one after two actions. The correct first price is 0.5. If the second price is incorrectly estimated as 0.2, the old equation now gives 0.1 for the first, the new one 0.8. Fixing the free limit still leaves room for a large error elsewhere.

## Did the targeted correction work?

All models used the same 3,072 training questions and 3,072 selection questions, with the [same features and article separation](SNELL.md). We compared 65 fits and 115,852 price settings. On the three prior evaluation panels we committed 147 decisions per question before diagnosing any complete paths. For each of 30,000 questions there are eight possible stopping decisions, giving 240,000 histories including those an actual service might never see. The table uses **no group premiums** to illustrate the behavior.

| Training reward | Raw zero prices | With positive deficit | Raw free reads | Log free reads | Raw area | Log area |
|---|---:|---:|---:|---:|---:|---:|
| Protect individual measures | 119,218 | 112 | 3.142 | 8 | 0.01072 | 0.01057 |
| Match the final winner | 87,138 | 80 | 4.291 | 8 | 0.12448 | 0.12379 |
| Recover a correct source | 109,573 | 95 | 3.222 | 8 | 0.00187 | 0.00184 |

The third column counts zero forecasts on histories where the recorded full answer could still recover a positive deficit. It is a subset of the second column. All log fits had zero such cases across all five premium settings. By construction they would even pay for useless observations if those cost nothing. The price integral of net utility fell slightly in each row. The original signed protected option fit gave 0.01072 and averaged 6.71 free reads. A correct endpoint does not imply a more useful decision curve.

[Training record](../results/reserve_fit.csv) · [By-step residuals](../results/reserve_residuals.csv) · [Integrated scores](../results/reserve_area.csv) · [74 price levels](../results/reserve_prices.csv.gz)

## Which criteria passed on the actual choices?

Changes are in percentage points versus buying all eight. Each row has its own setting from the design split. The primary method chose premiums of two on late examples and eight on hard examples, with a price of $1/1024$ per passage. All decisions use the same order of the eight passages and the same final scoring rule.

| Method | Reads | F1 change | Correct source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| **Log balance, protected loss** | **5.517** | **+0.010** | **+0.010** | **−0.241** | **−0.972** |
| Same model, target one read for average F1 | 0.935 | −1.344 | −0.130 | −7.377 | −33.645 |
| Same model, target one for the weakest group | 0.982 | −2.675 | +0.077 | −3.007 | −20.730 |
| Log balance, full winner | 1.974 | −0.032 | +0.037 | −0.550 | −3.375 |
| Average full-winner loss per remaining read | 1.448 | −0.803 | +0.127 | −0.819 | −6.089 |
| Whole full-winner loss | 2.292 | +0.034 | +0.033 | −0.238 | −2.236 |
| Current-error control | 2.849 | −0.626 | +0.123 | +0.080 | −0.208 |

**Primary test.** All four average quality limits passed in the pooled comparison, and one collection failed. The rule read 5.517 [5.465, 5.573] passages. It used the free answer zero times, stopped after one observation zero times and bought all eight on 3,154 questions. The 1% endpoint for change in hard F1 was −2.050 points. The permitted loss was one. The difference in mean F1 against the best fixed-count lottery at that cost was −0.019 [−0.080, +0.027] point. Neither work nor the stronger quality test passed.

**Secondary control.** The log prediction of the current error against a perfect answer, separate from the balance model, passed the four averages on every collection. It passed the stronger pooled quality check at 2.849 reads with four one-sided lower endpoints of −0.747, +0.064, −0.246 and −0.823 points. It lost 0.385 [0.243, 0.531] point against the fixed-count lottery at equal work. The previous [source clock](CHIME.md#how-much-work-remains) still needs less work and has a positive advantage on that comparison.

The 0.935-read option beat the best fixed lottery for average F1 by 3.042 [2.564, 3.476] points at that cost. It lost 33.65 points on hard cases versus the exhaustive service. This is why the matched-work and hard-case comparisons must be shown together. Central intervals use 10,000 paired article redraws. Secondary decisions are exploratory. These are replayed purchases, and any inference-time claim needs a measured service.

[Design sweep](../results/reserve_search.csv.gz) · [Selection](../results/reserve_selection.csv) · [Settings](../output/reserve-settings.json) · [Receipt checks](../results/reserve_actions.csv) · [Scores](../results/reserve_summary.csv) · [Article totals](../results/reserve_articles.csv.gz) · [Intervals](../results/reserve_intervals.csv) · [Fixed comparisons](../results/reserve_envelope.csv) · [Paired changes](../results/reserve_paired.csv) · [Decision](../results/reserve_decision.csv)
