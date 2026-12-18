# Does finer evidence resolution put the right words on screen?

[Word-pair forecasts](MIMOSA-CHOICE.md) · [Display rules](../MIMOSA-VIEWS.md) · [Chosen configurations](../results/mimosa_decision.csv) · [All 480 methods](../results/mimosa_val_summary.csv) · [Numerical bounds](../results/mimosa_val_proof.csv)

**Development result.** With the same book and question, increasing the number of likely quotations from 16 to 1,024 helped the primary sentence reader at every word limit. Giving it the mass of **every** possible interval produced exactly the same number of successes as 1,024. The main obstacle was already the forecast of which words matter. This is a selection experiment. It does not show improvement on independent data.

## How resolution differs from length

The reader assigns a probability to every candidate word interval in the five retrieved passages. Many different intervals may be enclosed by the same sentence. Add their weights to get the probability of interest in that sentence. One control keeps only the best few word intervals before adding. It uses the same fitted scores. A second control protects sentences that contain a cue but permits cutting other sentences. The output length and the number of intervals entering this calculation are two independent choices.

Each table entry counts **complete literal targets out of 480**, with all 16 development books retained. The final row is an envelope, with a different competitor allowed at each width.

| Policy | 48 | 112 | 224 |
|---|---:|---:|---:|
| Extended transport, whole sentences, 16 candidates | 164 | 278 | 311 |
| Same, 1,024 candidates | 167 | 286 | 322 |
| **Same, all candidates, primary** | **167** | **286** | **322** |
| Same full distribution, independent screens | 166 | 285 | 321 |
| Extended transport, cue protection after 1,024 candidates, nested alternative | 176 | 285 | 323 |
| Extended endpoints, cue protection after 1,024 candidates, selected independent control | 180 | 284 | 322 |
| Best of the 420 direct alternatives at each width | 182 | 288 | 325 |

The direct choice was made by maximizing the worst difference to the three direct maxima and then total count, with deterministic ties. The identical method selected the alternative in the primary coupled family. Independent decisions can remove earlier words. They remain a quality challenge at each individual width. The primary stays fixed for evaluation, including where the development alternatives look better.

## What still limits the result?

The [answer-key ceilings](../results/mimosa_val_bounds.csv) across the entire source were 308, 388 and 390 for a plain view, 285, 386 and 390 with cue protection, and 267, 385 and 390 with complete sentences. At 48 words the stronger sentence constraint alone prevents 41 potential successes. The primary had three empty short displays, no measured sentence breaks and no dropped words. All 384 nested policies passed the word-retention checks over all requests. These tests use the fixed sentence splitter. Preserving a sentence does not prove a correct interpretation.

The primary predicted 47.02%, 76.93% and 87.84% mean coverage of its modeled spans on the chosen displays. Literal hits were 34.79%, 59.58% and 67.08%. The labels in training and evaluation differed in availability. Solving the placement problem more precisely would still leave this mismatch. The [coupled optimizer](../results/mimosa_val_proof.csv) certified the maximum of its rounded sum on 477 of 480 requests and exceeded its greedy initial score on 34. In 388 cases a strict upper bound showed that a nested solution could not achieve the sum of the three independent optima for the model. In spite of this, realized coverage went up by one example at each width relative to the same reader with [independent placement](../results/mimosa_val_nested.csv).

## Reproducibility

The 691,200 [display records](../results/mimosa_val_record.csv) were produced and reproduced before any scoring. The first grading attempt stopped on a NumPy dimension mismatch in a ceiling assertion. Selecting an integer metric and a boolean subset in the same expression moved the policy axis ahead of the question axis. We separated the selections, added a [regression test](../tests/test_mimosa_grade.py) that rejects a permuted ceiling and repeated the grading. None of the forecasts, displayed words, selection rules or ceilings changed. Regrading and replay from the [public totals](../results/mimosa_val_books.npz) matched.
