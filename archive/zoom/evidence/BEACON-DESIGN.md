# Can we choose a useful set of passages without checking them first?

**The clearest case for buying several at once is when none is worth buying alone.** The cheap quotation might be quite good. Buying a passage gives up that quotation. After paying this cost once, a second passage could still be worth the extra work.

[Equation and proof](../THEORY.md#643-a-forecast-for-all-sets-of-passages) · [Design](../BEACON-FIT.md) · [Training sizes](../results/beacon_fit.csv) · [Settings](../output/beacon-settings.json) · [All selections](../results/beacon_selection.csv) · [Control outcomes](../results/beacon_controls.csv) · [Reproduce](../REPRODUCE.md#gp-fit-a-decision-before-seeing-the-full-readers-response)

## A small example

Imagine the full reader's choice is in the first, second or third passage with estimated probabilities 0.40, 0.35 and 0.25. We are asking about agreement with that choice. Suppose the cheap quotation matches with probability 0.37 and each paid read costs the equivalent of 0.10 in agreement. Checking just the first passage has net value 0.30. A reader requiring every next step to be worth taking stays with the quote. Buying all three has net value **0.70**. Spending a little more to measure the initial derivative at higher precision would still miss this opportunity.

## How to turn this observation into a field

Let $p_j$ estimate the probability that candidate $j$ wins when all are checked. The selected candidate of the cheap answer is $c$. Let $q$ estimate the probability that the cheap quotation also has the correct boundaries given that $c$ wins. Give later positions extra weight $r_j$ if desired. Set $w_j=r_jp_j$ and $b=w_cq$. For independent opening probabilities $x_j$ the expected weighted agreement is

$$
A(x)=\sum_j w_jx_j+b\prod_j(1-x_j).
$$

The first term tracks full winners in the purchased set. The second keeps the value of the cheap quotation when nothing is bought. A derivative with respect to $x_j$ gives the expected benefit of adding passage $j$ if the other choices are left unchanged. Integrating those derivatives along any path returns the difference in predicted value between its two ends.

There is a direct solution. Subtract the price of one read from each $w_j$. If the sum of the positive remainders exceeds $b$, buy all the passages with positive remainders. Otherwise keep the quote. This rule takes a single scan. It has the same maximum value as checking all 256 possible subsets of eight passages. If all we can do is buy a prefix, compare the net values of the allowed prefixes with the quote. An answer different from the full reader can still be correct.

## What was selected on 3,072 design questions?

We fitted the forecasts on 3,072 other questions. The first model learned which candidate the full reader would select. Another learned to predict the true source instead. The cheap match model used 2,743 cases in which the full reader agreed with the locator's choice of passage. An additional regression predicted all 16 signed human score changes for the alternatives to eight reads. [The design grid](../results/beacon_search.csv.gz) chose the least expensive setting in each family passing the four quality limits, using 131 late and 60 hard questions among the 3,072.

| Decision on the design sample | Mean reads | F1 | Source | Late change | Hard change |
|---|---:|---:|---:|---:|---:|
| Eight reads | 8.000 | 84.94 | 91.34 | 0.00 | 0.00 |
| Learned field, any set | **2.440** | 84.19 | 91.37 | −0.59 | −0.14 |
| Same model, no premiums | 2.836 | 84.96 | 91.41 | −0.76 | 0.00 |
| Require an immediate gain | 2.587 | 84.70 | 91.34 | −0.76 | −0.14 |
| Always buy at least one | 2.496 | 84.67 | 91.24 | −0.59 | −0.14 |
| Predict the human source | 2.165 | 84.20 | 91.24 | −0.59 | −0.11 |
| Use locator scores as probabilities after softmax | **2.128** | 85.04 | 91.60 | −0.76 | −0.14 |
| Choose one or eight | 3.030 | 84.89 | 91.44 | −0.76 | 0.00 |
| Choose zero, one or eight | 2.864 | 84.19 | 91.37 | −0.76 | 0.00 |
| Choose any of the five prefix actions | 2.965 | 84.76 | 91.28 | −0.76 | 0.00 |

The score-based alternative retained the learned conditional estimate $q$. The field setting used a price of 0.125 and added 32 and 8 to the weights for candidates in places four through eight in the retrieval and locator order, respectively. It could beat an immediate-gain rule on reads while still losing to a simpler estimate. Requiring all five actions to be available also need not help on a finite parameter grid. An available action can attract a prediction error.

**What remains uncertain.** These were the choices used to select the settings. With only 60 hard cases, a single additional complete mistake could change the subgroup score by 1.67 points. The held evaluation must use the unchanged forecasts and report the subgroups separately. The real cost of independently executing the chosen passage sets requires a fresh measurement.
