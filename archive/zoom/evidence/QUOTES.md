# Let complete quotations enter when they fit

**The largest measured improvement came from changing which screens were feasible.** On 919 long scientific extracts, locking two unrelated boundaries together left 34.65% of intermediate screens empty. Charging each entire quotation its actual word length brought that down to 3.16%. Allowing quotations from separate parts of the offer brought it to 1.32%. The choice of scoring equation made a much smaller difference.

[Design](../SUBVIEW-QUOTES.md) · [Second experiment](../SUBVIEW-SETS.md) · [How eligibility was set](ROUTE.md) · [Proof and counterexample](../THEORY.md#271-a-completion-of-the-interval-field-for-separated-quotations)

## 1. Change when quotations become available

Keep the same final extracts and the same sequence of word allowances as in the [expansion study](ROUTE.md). A quotation is a maximal group of adjacent source words in the final extract. The final choice can itself have used part of a sentence. “Complete” here means that this particular selection is never cut in half. The initial system required every boundary of an intermediate window to align both with a quotation and with the fixed eight-word grid. The replacement spends its allowance on full quotations of their actual size. It can wait when an indivisible piece is still too long.

The *interval* rule expands by adding quotations on either end of a contiguous sublist. The *separated* rule can also admit a distant quotation. Display all admitted material in source order. The latter is a different optimization problem because several quotations can together repeat evidence already seen.

| Rule | Medium contribution | Long contribution | Long words shown | Long empty | Long ordinary ROUGE-L |
|---|---:|---:|---:|---:|---:|
| Uncut, restricted to old grid | 5.76 | 7.36 | 39.35 | 34.65% | 11.23 |
| Interval of intact quotations | 17.47 | 15.25 | 92.48 | 3.16% | 20.28 |
| **Separated intact quotations** | **18.00** | **16.05** | 93.63 | 1.32% | 21.36 |
| Separated, additive estimate from direct interval scores | 17.66 | 15.81 | 93.54 | 2.72% | 20.98 |
| Separated, earlier word rule | 17.80 | 15.69 | 93.43 | 4.19% | 20.70 |
| Separated, greedy | 17.53 | 15.81 | 91.65 | 1.51% | 21.15 |
| Protected blocks allowed to cut a quote | 20.48 | 16.39 | 101.07 | 0.03% | 21.41 |
| Reference-assisted best separated order | 20.23 | 18.69 | 92.68 | 2.29% | 25.28 |

The contribution column fixes the denominator to the entire offer plus the reference, so showing less costs credit even when the visible snippet is a good match. Ordinary ROUGE-L uses the visible length and reference instead. All entries use proper intermediate screens. The different partial-block rule permits more choices. A point scored on this task is not a point of the original three-summary score.

The direct interval scores can decrease on extension. For separated sets we [convert their endpoint differences](../src/quotation_game.py) into nonnegative credits and scale them to the predicted total. This is a restricted comparator. The second experiment trains a direct model with set labels.

**All four structural tests passed.** Replacing the rigid grid with an interval of intact quotations improved the medium and long contributions by 11.71 [10.88, 12.55] and 7.90 [7.47, 8.31] points. Allowing separated quotations added 0.54 [0.35, 0.72] and 0.80 [0.66, 0.94]. The intervals use 5,000 paper bootstrap draws with family error 0.05 across four comparisons. Of the 919 long offers, 657 improved and 256 worsened in the latter contrast. The remaining six tied. Among the 853 short offers with at least two blocks, every offer consisted of **one** quotation. Every intermediate screen had to be empty. Adding one or two short, self-contained pieces at the time of writing the offer is a more promising remedy than adjusting the order of a single unit.

[Scores](../results/quotation_summary_remaining.csv) · [Intervals](../results/quotation_diff_remaining.csv) · [Older panels](../results/quotation_summary_older.csv) · [Costs](../results/quotation_cost_remaining.csv)

## 2. What information is missing?

Take the same source `abc`, divided into one-letter quotations. Against references `cab` and `acb`, every contiguous sublist has exactly the same ordered match length. Show `ac` by omitting the middle letter and the match is **one** against `cab` and **two** against `acb`. No function of the full contiguous score table alone can always predict the separated score. Finer samples of that table cannot resolve this ambiguity.

**One possible completion.** Treat a unit of evidence as a first visit followed by zero or more transitions to later blocks. At a block, divide each outgoing link mass by the block's predicted total to get the next-visit probability. Unused mass ends the path. Conditional only on the observed visit and transition totals, this is a maximum entropy path law. It preserves those totals but makes an assumption about longer dependencies. A displayed quotation gets credit when the path first meets a visible position. For a partially revealed display, a forward calculation determines how much unclaimed evidence can reach each block. A second calculation works backwards to see how much would remain unclaimed afterward. Multiplying the two gives a gradient for introducing more material there. The closed form and the derivative identity are in [§271](../THEORY.md#271-a-completion-of-the-interval-field-for-separated-quotations). The [implementation](../src/quotation_flow.py) can use either direct evaluation or the gradient.

**The residual is real.** Give this construction the actual path responses to a hidden reference and use them to order quotations. Long contribution rises to 17.47, above the learned 16.05 but below the 18.69 available from the full subset table. Even the best reference-assisted interval of complete quotations reaches only 16.72. A richer view over combinations can add useful information. This experiment does not identify a unique probability model of human comprehension.

**Computational limit.** With $r$ quotations the exact order search compares $r2^{r-1}$ extensions. Every subset inherits a cost, a first affordable display level and a forecast. A dynamic program over subsets gives the order with the best sum over intermediate screens. We also [computed every true subset score](../native/quotation_index.cpp) as a diagnostic, sharing prefix matches. On the new 919 long cases there were 16,596,608 subsets and at most 16 quotations per article. The exact reference calculation took 3.43 seconds in aggregate. The recorded field and search stages of the learned study took 1.48 and 2.51 seconds. Several alternative policies were measured. No full book with millions of independent quotations could support that exponential calculation.

## 3. Can we teach the network about separated quotations directly?

A stronger comparison measures features inside the actual quotations. Fit four 54,700-parameter models under a common budget. The first is taught the value only of the offered view. The second learns the contiguous path masses and completes them to sets. The third directly predicts how a sum of sixteen saturating functions changes with the selected subset. The fourth fits the path model using exactly the third model's sampled set labels. Each set fit sees 64 masks per offer. All receive the same whole-target labels. The latter pair isolates the different mathematical representations given identical sources of supervision.

| Reader | Medium | Long | Long error on separated masks | Training seconds for two seeds |
|---|---:|---:|---:|---:|
| Whole views only | 17.80 | 15.74 | 3.92 | 231.6 |
| **Path labels at quote boundaries** | 17.98 | **16.05** | 2.87 | 257.6 |
| Direct set predictor | 17.99 | 15.92 | **2.67** | 266.5 |
| Path with the same set labels | 18.00 | 16.04 | 2.70 | 335.7 |
| Earlier transfer from eight-word blocks | 18.00 | 16.05 | 2.90 | From the previous fit |

Three of the six primary differences have positive adjusted lower bounds. The new path-label model beats whole-only training at both lengths and the direct set model on long offers (+0.13 [0.04, 0.23] points). It ties the direct model at medium (−0.002 [−0.14, +0.15]) and the earlier block transfer at both lengths. The general criterion fails. In the matched-label follow-up the path model gains 0.12 [0.06, 0.18] points over direct set scoring on long extracts, with nominal coverage. Its advantage on medium offers is inconclusive. The direct predictor actually has lower mean error on separated masks. Errors averaged over all possible views do not necessarily reverse the most important ordering decisions.

The second study spent 11.83 seconds gathering common observations, 4.46 on the four fitted alternatives and 4.83 plus 3.33 seconds expanding the tables and selecting the long routes across its full menu. Earlier document encoding and creating final extracts are additional costs. The short task still has no meaningful choice of order.

[Training](../results/quotation_fit.csv) · [Orders](../results/sets_summary_remaining.csv) · [Six adjusted comparisons](../results/sets_diff_remaining.csv) · [Errors](../results/sets_error_remaining.csv) · [Feature and inference times](../results/sets_timing_remaining.csv) · [Search times](../results/sets_search_remaining.csv) · [Gradient and matched-loss tests](../tests/test_quotation_net.py)

**Implication.** Offer several intact source excerpts, permit enough space for each indivisible unit and keep the original words available. Before paying to fit a more complicated flow, check how often the user would actually change the order of those excerpts and whether that improves understanding.
