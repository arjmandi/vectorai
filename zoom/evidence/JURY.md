# Can we choose a better reply as the view grows?

**Yes on average. Individual answers can still get worse.** On 1,366 searches, holding out each of 19 books in turn, the learned comparison improved final word F1 from 30.66 to **33.45**. At least one decline occurred on **248** questions, down from **643** when always showing the latest answer. An even simpler model that scored each answer alone reached 33.72. On supplied passages the learned comparison scored 31.10, versus 30.16 for the latest answer and 30.48 for the single-answer model.

[Question and tests](../JURY.md) · [Proof](../THEORY.md#549-turning-inconsistent-answer-comparisons-into-values) · [Every prefix](../results/jury_scores.csv) · [By work](../results/jury_works.csv) · [Contrasts](../results/jury_effects.csv) · [Predictive error](../results/jury_errors.csv) · [Projection checks](../results/jury_project.csv)

## How the choice works

Imagine three answers. Our model expects the second to beat the first by three points, the third to beat the second by six, and the third to beat the first by three. The first two comparisons imply a nine-point change. Fitting one value per answer by least squares changes the three forecasts to **one, four and five**. They now add up. We can make one further correction. If two answers differ only in word order they must get the same word F1 against any reference. If an answer is empty it cannot beat a real reply. Every pair has [a measurable limit on how large a difference is possible](DAMAGE.md). Move the values as little as possible to obey all these limits. Display the highest value. Repeat using only currently visible replies.

We trained separate models on all other works to estimate either the grade of one reply, both grades in a pair, or the change between two replies. They use quantities such as whether answer words occur together in the visible passages and how much the two answers agree. The models never receive the book identity or reference at prediction. We kept each work in just one evaluation fold. A test rejected duplicate normalized questions crossing works within each panel. These are familiar collections. Folds have overlapping training sets, and a search question can also occur in the supplied-source experiment.

## Accuracy and stability

“Any decline” is a drop somewhere along the display path, even if the answer later recovers. Each search used three independent Qwen replies at 256, 512 and 1,536 words. Each supplied-source question used one, two, three and four of its marked passages. We averaged all 24 orders within each of 464 questions. The same subset reply is reused across orders.

| Show the answer selected by | Search F1 | Any decline | Supplied F1 | Any decline |
|---|---:|---:|---:|---:|
| First non-abstention | 30.65 | 0% | 18.42 | 0% |
| Latest | 30.66 | 47.07% | 30.16 | 54.01% |
| Highest agreement | 32.30 | 35.14% | 27.46 | 39.52% |
| Score each answer directly | **33.72** | 17.94% | 30.48 | 28.04% |
| Predict both grades together | 33.54 | 22.11% | 30.94 | 34.29% |
| Fit values to predicted changes | 33.51 | 17.94% | 31.10 | 33.30% |
| Also enforce every loss limit | **33.45** | **18.16%** | **31.10** | **33.31%** |
| Require over five predicted points to switch | 32.51 | 4.98% | 30.20 | 13.44% |
| Require over ten | 31.54 | 0.95% | 28.50 | 6.26% |
| Best seen using the reference | 39.67 | 0% | 37.18 | 0% |

Relative to the first reply, the projected rule improved **370** search answers and harmed **194**. Relative to the last it improved 310 and harmed 171. In searches the sequence of means was 29.97 → 32.42 → 33.45. With supplied passages the means were 13.25 → 20.32 → 26.36 → 31.10. In original book order the last of these fell to 30.30. The numbers describe different orders of presentation to the selector. The reader always received the available passages in book order and was never shown an earlier answer.

## Which part earns its cost?

All entries are changes in F1 points for the projected difference rule. The conditional 95% limits use 20,000 paired resamples of entire works, adjusting over all twelve comparisons. They condition on the already fitted, out-of-work forecasts.

| Compared with | Search | Supplied sources |
|---|---:|---:|
| Latest | **+2.79 [1.26, 4.16]** | **+0.94 [0.05, 1.81]** |
| Highest agreement | +1.16 [−0.15, 2.49] | **+3.64 [2.67, 4.79]** |
| One grade | −0.27 [−0.87, 0.36] | +0.62 [−0.06, 1.38] |
| Both grades | −0.09 [−0.94, 0.76] | +0.17 [−0.34, 0.76] |
| Both grades with projection | −0.10 [−0.95, 0.75] | +0.18 [−0.32, 0.73] |
| Same predicted changes without projection | −0.06 [−0.24, 0.08] | +0.003 [−0.07, 0.09] |

**The proof applies to numerical error.** Reported root mean squared error for changes in search fell from 21.28 points raw to 21.22 after enforcing consistency to 21.18 after the loss limits. The corresponding supplied-passage numbers were 20.46, 20.29 and 20.22. The largest measured constraint violation after correction was below $6\times10^{-17}$. The largest distance bound computed from primal and dual objectives was below $4.1\times10^{-9}$, subject to rounding. Projection changed the selected reply index on 20.20% of searches. Many changes correspond to equal answers. The last line of the table shows how little it changed actual F1.

**The answers may still be false.** On searches exact match rose from 8.78% for latest to 10.32%. The previous model's estimated two-way entailment rose from 15.71% to 18.03%, with cosine similarity increasing from 0.534 to 0.549. Estimated contradiction barely moved, from 29.57% to 29.40%. Requiring five points to switch raised it to 31.24%. These are automatic diagnostics against a single reference. A larger switching cost can preserve a mistake.

**No saving in model calls here.** Every policy in this study sees the same sequence, averaging 14.48 recorded seconds of generation for search and 10.12 with supplied sources. The experiments spent 437 CPU wall seconds across 114 fits and predictions, excluding feature preparation. A service would need to charge its own prediction time too. A practical open question is which additional replies to buy. A better choice among replies already generated is useful only when the cost of obtaining them is justified.
