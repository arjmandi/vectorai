# Can we guarantee a better prediction for a book and still show the wrong quotation?

[Proof](../THEORY.md#1036-what-is-the-largest-gain-we-can-promise-before-seeing-an-answer) · [Frozen choices](../ACACIA-DECISION.md) · [Development results](ACACIA-DECISION.md) · [Scores](../results/acacia_test_scores.csv) · [Displays](../results/acacia_test_displays.csv) · [Paired comparisons](../results/acacia_test_pairs.csv)

**The guarantee transferred to 1,799 of 1,800 requests.** At the iteration limit the selected forecast stayed unchanged on the last one. Applying the same procedure to the ridge forecast in a secondary comparison improved all 1,800. Both results concern the mean squared error over the available displays **within a question**. They say little about the one display we actually show.

## What was guaranteed?

There were 449,091 distinct display choices when counted separately for each question. One answer phrase implies a list of zeros and ones describing which displays include that phrase. The set of possible lists can be built from the source alone. All 1,800 actual lists matched that set when the grades were opened. The correction uses only this set and the initial forecast. It keeps an update when an integer inequality proves its mean squared error will decrease for every feasible list. It can change some individual probabilities in the wrong direction. Each question has the same weight.

| Forecast | Guaranteed improvements | Observed improvements | Worse | Mean squared error ↓ |
|---|---:|---:|---:|---:|
| Original fitted mean, selected on development | — | — | — | 0.1739804 |
| Certified after 16 iterations | 66 | 66 | 0 | 0.1739526 |
| Certified after 64 | 712 | 712 | 0 | 0.1737827 |
| Certified after 256 | 1,689 | 1,689 | 0 | 0.1735733 |
| **Certified after 1,024** | **1,799** | **1,799** | **0** | **0.1735182** |
| Last mixture without the per-question safeguard | 1,776 | 1,799 | 1 | 0.1735066 |
| Ridge original | — | — | — | 0.1735320 |
| Ridge corrected against its own original | 1,800 | 1,800 | 0 | 0.1730735 |

The selected correction reduced mean squared error by 0.000462 [0.000402, 0.000531] compared with its original. The mean guaranteed decrease was 0.000302 and the corresponding mean upper limit on the best guaranteed decrease was 0.000336. The observed reduction may exceed that upper limit because the actual labels need not be the least favorable ones. Against the best uncorrected forecast reselected in each draw, the mean gain was 0.000014 [−0.001007, 0.000496]. See [forecast comparisons](../results/acacia_test_reliability.csv).

## Did the selected words improve?

| 1,800 requests on 60 familiar novels | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Correct with the original fitted mean | 782 | 1,139 | 1,290 |
| **Correct with its certified correction** | **787** | **1,137** | **1,298** |
| Different source positions after correction | 816 | 1,041 | 1,144 |
| Gained a complete quotation | 11 | 9 | 16 |
| Lost a complete quotation | 6 | 11 | 8 |
| Best across 23,338 registered alternatives | 788 | 1,157 | 1,302 |
| Difference in points, paired 95% interval | −0.06 [−1.17, 0.11] | −1.11 [−2.06, −0.39] | −0.22 [−0.94, 0.06] |
| Best possible in this menu with the reference | 1,008 | 1,335 | 1,397 |

The selected method changed 3,001 of the 5,400 displays. **Only 61 changed complete-quotation success.** It gained 36 and lost 25. On the 112-word screen the strongest eligible comparator chose views independently. It dropped earlier words at the first expansion on 1,024 questions. Requiring nesting still leaves a ridge reader with 1,152 correct, 15 more than the primary. The primary preserved all earlier positions at every step and broke zero registered guards. It showed 1,743, 1,742 and 1,735 partial sentences respectively, counted across all questions. These checks do not prove negation or meaning was retained.

Across widths the average difference was +0.20 [−0.15, 0.56] against the initial fitted mean and −0.46 [−1.11, −0.26] against the strongest registered alternatives. The corrected ridge reader scored 790, 1,150 and 1,305. Its average difference from its own original was +0.19 [−0.17, 0.56] in the [secondary comparisons](../results/acacia_test_ablation.csv). The corrected ridge method was not the selected primary. These are exploratory 10,000-draw paired book comparisons. The strongest control is reselected inside every draw.

We should measure which **decisions** can be made safer when the scores improve. A usual average error over hundreds of displays gives very little weight to the pair that competes for the screen. The exact answers could already have been displayed 221, 198 and 99 additional times within the present menu. The remaining misses require a change to the menu, retrieval, source or evaluation conditions.
