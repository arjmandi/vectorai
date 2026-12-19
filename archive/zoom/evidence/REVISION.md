# Can we tell when an extra read will help?

**We learned when answers would change. We did not learn when they would improve.** The extra readers were most confident about replacing some of the first reader's correct answers. Charging for the extra passes reduced the appeal of this approach further.

[Design](../REVISION.md) · [Continuous formula](../THEORY.md#513-what-a-second-opinion-is-worth-across-a-continuous-range-of-displays) · [Fitted models](../results/revision_fits.csv) · [Saved local choices](../results/revision_local.csv) · [Audit](../REVISION-AUDIT.md) · [Reproduce](../REPRODUCE.md)

## What is the decision?

Consider a reader trying to name every person involved in an event. A short answer quotes only high-confidence names. Longer answers add names at their original positions. Silence competes with even the first name. We used the first model on every request. On 392 of 1,959 we also bought two more models and reconsidered the answer using all three. We decided which requests to buy before loading the additional validation scores for this experiment.

All three MiniLM readers were [trained locally](ENUMERATION.md). These are the endpoint, constrained-tag and independent-tag readers. We omitted the released specialist used [in the previous experiment](REFERRAL.md). We set aside 1,574 training questions by passage. Each of five folds supplied out-of-fold decisions used to train the priority rule. We analyzed expanded MultiSpanQA public validation. Earlier outcomes informed the question, and training and validation share some passages.

We swept the display charge continuously from 0.50 to 0.20. Our **integrated F1** pools hits, predictions and reference counts across that entire interval before forming the ratio. The central answer uses a charge of 0.35. Only the earlier comparison used 0.55 for its central decision.

## What did we gain?

| Rule | Input tokens | Integrated F1 | Central F1 | Perfect central sets |
|---|---:|---:|---:|---:|
| Endpoint scores alone | 531,355 | 67.21 | 67.35 | 1,138 |
| Endpoint with learned calibration | 531,355 | 66.91 | 67.11 | 1,129 |
| **Buy 392 by predicted value** | **777,601** | **66.75** | **67.01** | **1,135** |
| Buy 392 by binary uncertainty | 791,083 | 67.22 | 67.48 | 1,144 |
| Always buy and calibrate all three | 1,594,065 | 66.85 | 67.13 | 1,137 |
| Always take the simple average | 1,594,065 | 67.28 | 67.61 | 1,146 |

[All allowances](../results/revision_integral.csv) · [Three display levels](../results/revision_displays.csv) · [Paired uncertainty](../results/revision_pairs.csv)

The selected method processed **48.78%** of the full token count. The first model alone used less work and scored higher. All eight adjusted intervals included zero. Compared with paying for the complete calibrated combination, the interval ran from −0.71 to +0.50 points. This fails the promised lower limit of −0.50. We resampled 1,941 passage groups 10,000 times at fixed allocations. On the 1,691 questions with new source texts, the integrated result was 65.99 versus 66.17 for the calibrated first reader. This is a count of neural inputs replayed from earlier runs. It establishes no time advantage.

The 392 purchases opened 2,531 additional candidate names, of which 30 were missing reference names. With that allocation fixed the three views showed 2,077, 2,273 and 2,699 answers. **Every previous quotation stayed at the same address.** Complete sets correct rose from 1,118 to 1,135 and then fell to 1,097. At the middle price, changing from the first to the combined reader would have removed 121 names, moved eight others and introduced 187. Zoom and revision remain distinct operations.

## Where did the forecast fail?

A useful second read changes the expected number of correct names minus the display charge. Our small regressor estimated how much the combined reader would regret retaining the first display. Its [correlation](../results/revision_association.csv) with that estimate on validation was 0.424. With an actual change in the central list it was 0.543. With the true gain across prices it was **−0.042**. Directly learning the signed gain also failed, with a correlation of −0.082.

On the 392 requests the combined reader valued its own changes at +28.64 units in total. The answer key gave **−6.44**. Among those decisions 145 improved and 149 worsened. The changes gained 4.08 units on multiple-answer questions, lost 3.21 on single-answer questions and lost 7.31 on empty ones.

We decomposed the difference using the fraction of display prices at which each name or empty answer appears. If a name is added at only one third of the prices, it contributes one third of an observation. A name that never changes contributes nothing. The figure in the last column is how much that kind of change contributed to actual minus predicted gain.

| Change in exposure | Forecast correct | Observed correct | Contribution |
|---|---:|---:|---:|
| Show a name more often | 37.95% | 31.21% | −12.00 |
| Show a name less often | 21.35% | 34.12% | −15.88 |
| Fall silent | 40.67% | 26.72% | −3.13 |
| Depart from silence | 15.75% | 28.72% | −4.06 |

[All movements](../results/revision_movements.csv) · [Exact accounting](../results/revision_identity.csv) · [All controls](../results/revision_benefit.csv)

The clearest error was withdrawing names. The combined reader gave them too little credit. Its [average ten-bin calibration error](../results/revision_calibration.csv) over all proposed names was only 0.96 percentage points. Calibration on *changed decisions* is a different requirement. A [twenty-question example](../THEORY.md#515-a-calibrated-more-accurate-probability-estimate-can-still-send-the-wrong-answers) proves that a perfectly calibrated model with a lower squared error can still make more wrong decisions. An independent calculation split the price range at every switch for both readers. Over 3,300 segments the largest per-question difference from the closed integrals was below $2.3\times10^{-15}$.

**Design implication.** Keep a user's displayed evidence fixed when changing resolution. If a new reader wants to retract an earlier name, evaluate that specific action on withheld examples. Merely predicting disagreement can concentrate spending on unreliable changes.
