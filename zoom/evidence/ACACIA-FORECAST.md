# Can we estimate whether a passage contains the answer?

[Forecast plan](../ACACIA-FORECAST.md) · [Frozen choices](../results/acacia_choice.csv) · [Model fits](../results/acacia_val_fits.csv) · [Source checks](ACACIA-INPUTS.md) · [Correction rule](../ACACIA-FLOW.md) · [Placement test](../ACACIA-DECISION.md)

**A simple fitted model closed most of the gap on the 16 development books.** For a question and a set of exact excerpts, predict the chance that the requested phrase is visible without joining text across gaps. Count a negative outcome when the phrase is absent from the source. Squared probability error measures confidence as well as correctness. For example, 0.9 costs 0.01 for a hit and 0.81 for a miss.

## What was held out?

For each of four rounds, estimate the six models on twelve books and predict the other four. Compute the mean squared error over distinct displays for one question and then average the 480 questions equally. Some earlier models already used these books. This is a choice among models on development data. The separate comparison books remain excluded from fitting. The question is whether forecasting improves estimates before enforcing any constraints between displays.

| Estimate | Error ↓ |
|---|---:|
| Original interval model | 0.201265 |
| Gentle copy | 0.195444 |
| Field copy | 0.197079 |
| Exact copy | 0.196190 |
| Mean of the four original estimates | 0.192014 |
| Ridge, penalty 0.01 | 0.170889 |
| Ridge, penalty 0.1 | 0.170746 |
| Logistic, penalty 0.001 | 0.172836 |
| Logistic, penalty 0.01 | 0.171601 |
| Trees, 64 rounds | 0.176991 |
| Trees, 160 rounds | 0.183063 |
| **Mean of the six new fits** | **0.170568** |

The frozen rule chose the six-model mean. The difference of 0.000178 from the best ridge model is small. Every model remains a direct competitor. No inference speed or reader accuracy follows from this table.

## What protects the comparison?

Each of the 119,370 distinct displays has the same 181 inputs for all learned methods. For all 480 actual references, the word-address test agreed with a search of the visible text at every display. The complete vector of hits and misses was present in the [precomputed set of possible outcomes](ACACIA-INPUTS.md) for every question. Rebuilding the inputs, fitting the four folds and quantizing the forecasts reproduced every saved probability. The [minimax guarantee](../THEORY.md#1036-what-is-the-largest-gain-we-can-promise-before-seeing-an-answer) applies to squared error. The [runner-up test](../THEORY.md#1037-can-a-nested-quotation-have-a-certified-runner-up) concerns the ordering of displays. A gain in one can leave every returned word unchanged.
