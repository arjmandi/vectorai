# Can we afford to read every question only halfway?

[Full task](ABSENCE.md) · [Early readouts](../ABSENCE-DEPTH.md) · [Price of a later choice](../ABSENCE-PRICE.md) · [Budget](../ABSENCE-CAP.md) · [Service plan](../ABSENCE-SERVE.md)

A teacher might ask whether an extra page will help before paying to read it. In this experiment a page is four more layers of the same transformer. We can compute a quotation at layers 4 and 8, carry the state forward, and read all 12 layers only for selected cases. An important complication is that going from 4 to 8 buys both a different answer **and a better chance to decide if 12 is worthwhile**.

## A stronger start

All ten folds follow the [unseen-relation study](ABSENCE.md). A four-layer bidirectional flow readout on the shared fourth-layer state scored **45.42** F1 compared with **34.57** for a linear head. The difference was +10.85 points [7.77, 14.17]. At the eighth layer it was **61.16** versus **58.68**, a gain of 2.48 points [0.58, 4.48]. These are ancillary comparisons. The ranges use the same six-way adjustment as the main study without claiming family-wide coverage for all additional inspections. The flow has more capacity and its evaluation takes time. These results do not isolate recurrence from extra trainable maps. The final model achieved **66.06** for a set of quotes and a separately fitted model scored **66.05** with ordinary endpoints.

## Paying the bill in advance

Per fold, only training examples withheld from fitting the neural reader supplied the learned prices. That fold's development cases supplied thresholds and a reference F1. We learn to predict the change in twice the number of correct nonempty answers minus that F1 times the change in nonempty predictions. This prices the numerator and denominator of the scoring rule. A continuation has an additional price proportional to its actual input token count. The [derivation](../THEORY.md#331-future-decisions-under-a-nonlinear-scoring-rule) distinguishes an optimal choice using exact conditional expectations from a fitted forecast.

The planned tariff reached **50.37%** of full token-layer work spread over the 120,000 test occurrences, with six of the ten folds overspending. Individual folds spent between 47.68% and 53.61%. F1 was 59.86, 6.34 points above the best fixed mixture at the realized cost [5.25, 7.12] and 6.20 below the full model. It failed both the cost and quality requirements. [Prices and grades](../results/absence_budget.csv) · [First set of contrasts](../results/absence_budget_effects.csv)

A second strategy, specified after observing the first fold's cost and before opening the test quality scores, makes a strict reservation. In each batch choose the earliest upgrades using a forecast of the distribution of later prices. Then actually read to the intermediate state on those requests and rank the upgrades to layer twelve. Spend only what is left. The [cap](../THEORY.md#335-reserving-extra-layers-before-seeing-them) holds for each batch even with a bad forecast. Both costs and quality are measured on every occurrence. The schedule uses sorted hashes with batches up to 512.

| Work allowed | Work used | F1 | Best fixed mixture | Correct positives | False positive on negative |
|---:|---:|---:|---:|---:|---:|
| 40% | 39.976% | 53.46 | 48.59 | 30,856 | 11,916 |
| **50%** | **49.987%** | **59.61** | **53.36** | **33,972** | **9,196** |
| 62.5% | 62.486% | 62.94 | 59.29 | 36,736 | 9,333 |
| 75% | 74.989% | 64.10 | 62.56 | 38,044 | 9,823 |
| 87.5% | 87.486% | 64.71 | 64.45 | 38,884 | 10,403 |
| Full set reader | 100% | 66.06 | 66.30 | 40,673 | 11,610 |

Each fixed comparator can use the best mix of six policies **chosen with the test scores** in each fold. It cannot change that mix for an individual question. It can leave some work unused. The [exact upper envelope](../THEORY.md#333-the-best-query-independent-mix-at-an-observed-bill) mixes expected counts before computing F1. A weighted average of precomputed F1 scores would be a different benchmark. We keep the original thresholds throughout. The envelope at full cost may choose a different reader in each fold.

## Which part of the decision mattered?

| Alternative at half work unless indicated | F1 | Reservation minus alternative, points | Adjusted range |
|---|---:|---:|---:|
| Best fixed mixture | 53.36 | +6.25 | +5.09 to +7.06 |
| Jump from 4 to 12 | 56.73 | +2.88 | +1.90 to +3.84 |
| Choose by confidence | 56.43 | +3.18 | +1.72 to +4.46 |
| Reserve a constant share from development | 59.57 | +0.04 | −0.07 to +0.16 |
| Always 12, full work | 66.06 | −6.45 | −8.97 to −4.36 |

Each paired resample gives one weight to a property across both of its appearances, recalculating the comparator envelope. The five primary comparisons use 5,000 draws and a two-sided Bonferroni adjustment. The intervals condition on the realized schedules. They do not simulate what recalibration and a new batch composition would do. [Observed alternatives](../results/absence_cap.csv) · [Differences](../results/absence_cap_effects.csv)

The gain over a fixed mixture is substantial. The more elaborate scheduling forecast adds little. Current risk scored 59.00, a rule ignoring future options 59.44, and the same reservation with linear heads 54.43. At half work, 66,778 questions stopped at 4, 42,242 at 8 and 10,980 at 12. Comparing exact success including negative decisions, early stopping lost **8,448** correct positives and **2,244** correct negatives from full depth. It fixed **6,405** errors. It withholds more often, including on questions the full model could answer.

**Verdict.** Adaptive depth helped under the same token-layer allowance. Even at 87.5% work the reader missed the one-point quality floor of 65.06. The work count excludes padding, readouts, scheduling, tokenization and varying attention cost. It is not a measured speedup. Any system that changes the output rule must also give a fixed competitor the same opportunity. The [independent timing protocol](../ABSENCE-SERVE.md) counts actual service costs.
