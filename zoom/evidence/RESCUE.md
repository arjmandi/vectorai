# Can we recover the answers missed by the first locator?

**A secondary reader averaged 1.0758 full passage evaluations against 2.2704 for the best eligible fixed mixture on the original 30,000 questions.** Its four lower uncertainty estimates met the quality limits there. This is a 2.11-fold reduction in the number of evaluations against that comparison. It is an exploratory choice among many policies. It still exceeded one evaluation. It lost to fixed choices on adversarial questions at the same allowance.

The primary reader cleared the four sample means on all five panels and missed the uncertainty tests. The largest improvement on previously difficult questions came from varying how much we rely on the first locator.

[Fit decision](../RESCUE-FIT.md) · [Evaluation contract](../RESCUE.md) · [Derivation](../THEORY.md#699-how-to-turn-off-the-first-locators-influence) · [Rebuild](../REPRODUCE.md#hs-remove-the-initial-locator-from-a-second-estimate) · [Prior comparison](SCOUT.md)

## A second opinion can help and hurt

The first estimate has seen the words highlighted by the cheap locator. The second sees the question, paragraph length, retrieval scores, words and how those words are arranged in the paragraph. We removed every observation tied to the highlighted location. Both can also assess the full answer to a purchased paragraph. For a third prediction we move three quarters of the way from the second forecast to the first in log odds. The gradient gives the change in belief along that path. The endpoint calculation is exact up to rounding.

Among 480 questions where the locator originally ranked the right source fourth or worse, the classifier that used the locator gave it top rank **51 times**. With the locator hidden that rose to **91**. On all 30,000 questions the count fell from 26,909 to 26,551. The intermediate forecast got 26,895 overall and 60 of the hard questions. If all answers were available, omitting the locator in the second assessment raised correct first choices on the hard group from 142 to 179. This last analysis uses all eight readings to compare forecasts. It is separate from the sequential experiment.

On the same 30,000 requests the primary bought the correct source on 348 hard questions and kept it on 271. Suppressing its last vote left purchases unchanged and raised the number kept to 294. Adding that vote **gained 0.347 [0.266, 0.436] points overall and lost 3.236 [1.863, 4.827] on the hard group**. The first and last decisions need different levels of protection.

[Fit sizes](../results/rescue_fit.csv) · [Forecast totals](../results/rescue_forecasts.csv) · [Calibration](../results/rescue_calibration.csv) · [Acquisition and final choice](../results/rescue_paths.csv) · [Loss decomposition](../results/rescue_stages.csv) · [Paired changes](../results/rescue_paired.csv)

## How well did the primary reader travel?

The primary used the intermediate forecast to begin, left out the locator when interpreting each new answer, then included a final assessment of each paid answer by that second classifier. It used the trade rule that accounts for the possibility of displacing a correct answer. The thresholds allowed extra room on the two small groups during design. The four evaluation losses must each be no more than one percentage point against the unmodified eight-read reference. The last two columns report F1 on the questions where retrieval or the locator initially ranked the correct source fourth or worse.

| Primary | Reads | F1 change | Source change | Low retrieval | Low locator |
|---|---:|---:|---:|---:|---:|
| Original 1 | 1.088 | −0.959 | +0.270 | +4.158 | +0.308 |
| Original 2 | 1.113 | −0.651 | +0.580 | +5.226 | +2.107 |
| Original 3 | 1.064 | −0.621 | +0.410 | +5.459 | +2.191 |
| **Original pooled** | **1.0884** | **−0.744** | **+0.420** | **+4.950** | **+1.543** |
| SQuAD development | 1.231 | +0.760 | +2.015 | +3.738 | +4.341 |
| AdversarialQA | 2.500 | +0.999 | +5.733 | +3.385 | +1.913 |

On the pooled sample its 1st percentiles were −1.044, +0.100, +2.535 and −2.365 points over 10,000 paired article resamples. The corresponding cap choice averaged 1.0061 evaluations and lost 4.329 points on the hard group. Across 7,992,000 design settings, 386 met the ordinary four design targets at one evaluation or less. None also met the earlier absolute-change safeguard or the new buffer. Seven selected choices passed the four ordinary means at one evaluation or less on the original pooled questions. None passed all five uncertainty tests on any panel.

[Design grid](../results/rescue_sweep.csv) · [Prices](../results/rescue_selection.csv) · [Frozen choices](../output/rescue-settings.json) · [Service records](../results/rescue_service.csv) · [Traces](../results/rescue_actions.csv) · [Read counts](../results/rescue_counts.csv) · [All estimates](../results/rescue_summary.csv) · [Uncertainty](../results/rescue_intervals.csv) · [Passes](../results/rescue_decision.csv) · [Article totals](../results/rescue_articles.csv.gz)

## The lowest observed work that passed the pooled quality checks

The most economical qualifying secondary reader, `lift_trade_3_4_0_buffer`, used the same starting blend, returned to the full input after a purchase and omitted the final vote. Its opening and continuation prices were 0.125 and 0.08839. It raised the unmodified final score by twice the log rank weight. It gave the right address on 292 of the 480 hard questions. Reading all eight with the original scoring rule did so 253 times.

On the pooled set it changed overall F1 by −0.538 points, source by +0.190, low retrieval by +5.532 and low locator by +4.262. The one-sided lower estimates were −0.777, −0.088, +2.910 and +0.602. The upper estimate for mean work was 1.1249. Only one of the three separate panels passed all four quality checks with uncertainty. The secondary method was chosen after seeing results and the uncertainty estimates have no correction for that choice.

| Collection | Minimum fixed work | Primary F1 lead at its work [95%] | Secondary work | Secondary F1 lead at its work [95%] |
|---|---:|---:|---:|---:|
| Original 1 | 2.739 | +0.167 [−0.222, 0.495] | 1.067 | +0.451 [0.054, 0.828] |
| Original 2 | 1.952 | +0.627 [0.216, 0.992] | 1.107 | +0.822 [0.436, 1.168] |
| Original 3 | 1.946 | +0.771 [0.298, 1.192] | 1.054 | +0.966 [0.450, 1.391] |
| **Original pooled** | **2.270** | **+0.523 [0.276, 0.748]** | **1.076** | **+0.749 [0.496, 0.986]** |
| SQuAD development | 1.426 | +0.126 [−0.315, 0.511] | 1.200 | −0.157 [−0.684, 0.295] |
| AdversarialQA | 0.875 | −1.058 [−1.565, −0.712] | 2.321 | −1.417 [−2.018, −0.888] |

The 5,508 fixed choices include every new starting order, both final scores, zero purchases and the previous 3,708 choices. The minimum uses the four sample means. The equal-work comparison optimizes overall F1 alone at the reader's actual mean work and the fixed reader may spend less. All improvements to the fixed comparison are available to it in every resample. The best two-read F1 on the original pooled set improved from 85.352 to 85.705. This reduced the earlier fixed minimum from 2.465 to 2.270. Timings must still charge the reader for the index, forecasts, intermediate rounds and final decision.

[Minimum work](../results/rescue_limits.csv) · [Mixture](../results/rescue_shares.csv) · [Exact certificate](../output/rescue-fixed.json) · [New totals](../output/rescue-totals.npz) · [Depth results](../results/rescue_depths.csv) · [Equal-work differences](../results/rescue_envelope.csv)
