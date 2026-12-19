# Can another price reach one paid read?

**No opening and continuation prices in this family reach one paid read per question while protecting all four scores on the design sample.** This remains true if a reader can mix policies and consult the answer key when choosing among the paid replies that could survive a rank bonus. Letting it return any paid reply, including one beaten on both score and priority, changes the result.

[Question and scope](../SWEEP.md) · [Earlier grid](TILT.md) · [Proof](../THEORY.md#679-eliminating-the-price-grid-from-a-lower-bound) · [Verification](../REPRODUCE.md#hg-test-all-opening-and-continuation-prices)

## What is the least work possible?

The 3,072 design questions have eight possible paid replies apiece. The free answer is the locator's first proposal. Each method may lose at most a point of answer F1 and a point of correct source selection against exhaustive scoring. The same F1 limit applies separately to the 131 questions whose source was initially low in retrieval and the 60 where it was low for the locator. These are sample means. A gain on one question can compensate for a loss elsewhere in the same group.

| Final choice after paying | Minimum paid replies per question | Meets the one-read budget? | Quality limits reached exactly |
|---|---:|---|---|
| Highest direct score | **1.272068** | No | Overall, late and hard F1 |
| Oracle with rank restrictions | **1.111074** | No | Overall and hard F1 |
| Oracle with every paid reply | 0.995426 | Yes, in hindsight | Overall and hard F1 |
| Oracle with paid replies and the free proposal | 0.912206 | Yes, in hindsight | Overall, late and hard F1 |

Only the first row can return an answer using ordinary observations alone. Its settings and mixture also used the entire design set. In the next three rows **the oracle knows the grades of the answers** and can choose differently for every question and purchase count. The last row has about 0.088 reads of margin for the cost of imperfect choices, under the same four requirements. An oracle falling within a budget does not show how to learn the required decisions.

For the second row, consider a paid reply with a strictly higher direct score and at least as much priority as a rival. No nondecreasing bonus on priority lets the rival win in real arithmetic. We allow the oracle to choose any remaining reply, including choices that a single bonus shared across all questions might never produce. This is why the lower bound also holds for a reader using those bonuses.

## Why this goes beyond a grid search

The [earlier grid](TILT.md) found no success among 8,013,312 entries. A closer price between two settings might have changed that result. Here, any opening price splits questions at a rank boundary, including the two extremes. A question reaches its third read only if it cleared **both** earlier continuation decisions. Sorting the running minimum of those scores splits the entire real price axis into finitely many intervals. Tied opening groups enter together. Across two forecasts, eight premium pairs and five opening rules this gives **5,184,983,430 pairs of price intervals**. Many lead to identical decisions.

For each of the four rows, a lottery over three or four complete decisions actually attains the stated cost. A separate set of four nonnegative prices converts a loss of quality into extra cost. Summing this priced cost over the questions and taking the minimum over every price pair gives a bound for any lottery. The [integer verifier](../src/sweep_check.py) checks 320 such minima, the grades of every selected action and the exact fractions in each mixture. It gave the same lower and upper cost in every row. The displayed decimals are rounded.

[Table sizes](../results/sweep_inputs.csv) · [Search history](../results/sweep_prices.csv) · [Bounds and exact fractions](../results/sweep_bounds.csv) · [Mixtures](../results/sweep_mix.csv) · [All inequalities](../results/sweep_inequalities.csv) · [Rank data](../output/sweep-ranks.npz) · [Actions and prices](../output/sweep-policies.json)

## What this rules out

Tuning those two prices more finely cannot solve this design problem. A useful change would affect what is known before paying, the order in which the reader asks for evidence, how it interprets a reply or the answers available to it. The bound fixes the recorded predictions, orders, observations and quality measures. It says nothing about a new predictor, a different set of questions or wall time. The 1.452-read result came from **30,000 other questions**. Comparing it to this lower bound would mix populations.
