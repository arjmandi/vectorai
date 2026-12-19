# Can we tell which quotation to keep?

[Half-work comparison](EXITS.md) · [Decision plan](../RECALL.md) · [Proof and bounds](../THEORY.md#368-is-the-next-action-to-quote-combine-or-refuse) · [All scores](../results/recall_macro.csv)

Our earlier 12-layer reader sometimes gave a better answer at layer four or eight. We tested keeping those earlier quotations as options. With the references visible, the best possible choice at the new half-work schedule would score **82.43 F1**. Our learned decision scored **59.46**. Replacing the list of options with a better forecast of when to stop did very little. This identifies a problem in recognizing the right answer when it is available.

## An experiment on the same recorded proposals

All ten [published relation folds](ABSENCE.md) and 120,000 occurrences are retained. The test grades of earlier systems were known. The estimates here are exploratory. Each fold fits only on the 128 unused training examples per training property. The reference score comes only from that fold's development set.

At depth 4 there are two possible nonempty answers, a selected phrase or a disjoint set. A further four layers supply two more, then two at depth 12. Earlier answers remain eligible. The reader can always choose silence. Fit a small tree ensemble to predict the exact correctness of each whole answer from confidence features, agreement across stages and basic cues in the question. If the best probability exceeds half the reference F1, emit that quotation. Otherwise withhold. This threshold is optimal for the ratio of expected counts **if** the probabilities are correct and the reference is the optimum. Neither condition is assured. The [derivation](../THEORY.md#368-is-the-next-action-to-quote-combine-or-refuse) explains the distinction.

Train a second pair of models to forecast how much another stage will help, using four held-out partitions of training subjects for the outcomes of the new decision rule. Keep the same strict cap on unpadded transformer token-layers in each batch. Every question first pays four layers. The original and revised schedules each spend **49.987%** of full work. Reading or combining the options has separate costs. These replays cannot demonstrate a service speedup.

| Schedule and choice under the half allowance | F1 on all | Negative rejection | F1 on several values |
|---|---:|---:|---:|
| Original schedule, previous collection | 59.61 | 84.67 | 11.64 |
| Original schedule, single quote | 59.87 | 84.68 | 2.44 |
| Original schedule, new chooser with history | 59.40 | 86.62 | 4.68 |
| New schedule, previous collection | 58.86 | 82.15 | 16.89 |
| New schedule, best recent proposal | 59.83 | 87.40 | 3.94 |
| **New schedule, new chooser with history** | **59.46** | **87.33** | **3.27** |

The new chooser returned an earlier quotation **8,280** times. It correctly answered 32,510 positives and gave 7,603 false positives on negatives. That is 1,462 fewer correct positives and 1,593 fewer false returns than the old system. Looking at the 1,434 multi-value cases explains one loss. The new chooser selected a collection with different words from the corresponding single phrase only 22 times. **21 were correct.** It could not recognize how much more often a set was needed. Keeping the same schedule and going back to the original collection rule correctly answered 213 instead of 36 of those 1,434 cases. The gain there cost accuracy on other cases. [All counts](../results/recall_cases.csv)

The new chooser's top probability before withholding averaged 33.90% against 33.00% correct proposals. Ten-bin absolute calibration error weighted by count was 4.62 points compared with 6.18 using just the most recent stage. The corresponding squared errors were 0.1368 and 0.1379. Better aggregate calibration did not deliver the right answer in the rare group. [Calibration totals](../results/recall_reliability.csv)

## How much remains possible?

| Decision with the reference visible | At 40% | At 50% | At 75% |
|---|---:|---:|---:|
| New schedule, only last proposals | 76.59 | 80.16 | 84.55 |
| New schedule, every paid proposal | 77.85 | 82.43 | 87.92 |
| Best possible schedule, single quotes | 89.63 | 89.70 | 89.70 |
| Best possible schedule, all quotes | 89.98 | 90.06 | 90.06 |

The [perfect chooser](../THEORY.md#370-exact-upper-bound-with-a-known-answer-key-and-a-hard-budget-per-batch) never returns a wrong answer. At each batch it buys available correct answers in order of increasing extra cost. This is the exact integer optimum for the saved paths, verified also on exhaustive small cases. At the half-work point, 49,169 of 60,000 positives can be supplied within the caps. The remaining gap includes missing phrases and incomplete labels. It does not imply a real policy can reach 90.06. The true bottleneck includes predicting whether a proposal is correct before seeing the answer key. [All bounds](../results/recall_oracle.csv)

## Comparison with strong fixed alternatives

The new policy beat the best fixed mixture including each of the new readouts at the same work by **4.61** points [3.48, 5.20]. The [mixture](../results/recall_front.csv) may select using the test scores separately in each fold. It includes 21 fixed policies and can leave work unused. Relative to the original adaptive rule the difference was **−0.15** points [−0.76, +0.33]. Relative to keeping the new chooser and using the old schedule it gained **0.05** [−0.29, +0.39]. Full-depth use of the same choices scored 65.61 and the original full-depth reader scored 66.06. The new adaptive rule trailed by **6.16** [−7.94, −4.77] and **6.61** [−9.50, −4.32] respectively.

Ranges use 5,000 common resamples of the 120 properties with a Bonferroni adjustment for these five comparisons. They condition on realized choices and recompute the fixed frontier. The [grade script](../experiments/recall_grade.py) includes a [correction](../RECALL-INDEX.md) made before seeing any new scores. [Comparisons](../results/recall_effects.csv) · [Sealed choices](../RECALL-PREDICTIONS.sha256) · [Results](../RECALL-RESULTS.sha256)

**Implication.** More access to the same candidates has not closed the gap. A useful next test has to change the early representation or improve the ability to distinguish complete evidence from a plausible fragment. The largest arithmetic opportunity here would be a competent reader trained to use fewer transformer layers from the beginning.
