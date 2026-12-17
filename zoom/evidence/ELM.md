# Which parts of the next question need more layers?

[Protocol before transfer](../ELM.md) · [Earlier 29 articles](VANTAGE.md) · [How to repeat the run](../REPRODUCE.md#jq-stop-updating-some-question-positions-on-a-complete-article) · [All measured times](../results/elm_summary.csv) · [Paired uncertainty](../results/elm_effects.csv)

## What the smaller calculation actually sees

Imagine that the article is already in memory. A fresh request consists of the question, four possible answers and a short instruction. We let Qwen3-4B-Instruct-2507, with four-bit weights, process all this new material through 24 of its 36 layers. We then let twelve positions change for four more layers. A learned vote at layer 28 returns one of four letters. The article stays complete at every layer we use. No answer from a previous request enters the new one.

**What should keep changing?** To see why the value of a word matters, consider three attention weights 0.55, 0.35 and 0.10 on scalar values 0, −1 and 3.5. Their weighted mean is zero. Increasing the log weight of the first word has zero effect. Increasing the log weight of the last word has the same local effect in magnitude as increasing that of the second, even though its attention is much smaller. In a real head we sum squared lengths of these derivatives over heads, the last eight queries, and four layers. The [calculation](../src/elm_reader.py) holds only the current head's other inputs fixed. Upstream effects and group deletion are different interventions.

For the closest attention comparison, use [cross-layer attention aggregation](https://proceedings.mlr.press/v306/mcdanel26a.html). It takes a maximum over the same four layers of the summed attention, then smooths over seven positions. We adapted its score to this particular problem of shortening the **question** while preserving the whole article. This does not benchmark that paper's full architecture. The other controls use one attention layer, the ends of the six sections of the request, its final positions, or equal spacing. Always preserve the final position and the original rotary coordinates.

## Why we waited for layer 24

The [initial 180 questions](../results/elm_screen_all.csv) were used to screen 120 possibilities. At twelve positions with the differential score, the number correct out of 180 depended strongly on the cut. Inactive positions can be deleted or frozen. In the latter case each subsequent layer uses its own normalization and projections to make fresh keys and values from their last states.

| Stop most updates after layer | Delete | Freeze | Difficult correct with freezing, of 55 |
|---|---:|---:|---:|
| 8 | 41 | 43 | 12 |
| 12 | 40 | 46 | 13 |
| 15 | 47 | 44 | 15 |
| 20 | 93 | 106 | 29 |
| 24 | 121 | 145 | 39 |
| Continue all positions to 28 | 145 | 145 | 41 |

[The other 354 development questions](../results/elm_confirm_all.csv) narrowed the settings to one per family. The 12-position differential reader got 296 right versus 297 with the complete vote. It corrected four answers and lost five. The four-layer attention score got 299 right and the single-layer score got 300. All selected methods froze after 24. The structure rule selected 24 positions, so we added its 12-position counterpart for a matched test. These are selection results. Shared work on these two groups cannot be used to claim a speed gain.

## What transferred to 31 other articles

**One simpler forecast met both observed quality targets. The differential selector missed both.** The full 36-layer model answered 395 of 509 questions correctly. Both references answered 130 of the 190 difficult questions correctly. Staying within one percentage point of each reference therefore required **390 overall and 129 difficult**. Only the full model and a single forecast using the changes up to layer 28 passed both thresholds here. The layer-28 vote that beat the full model on 29 previous articles got ten fewer right in this sample.

All methods answered the same questions in 81 groups. **Fixed** and **lost** count changes relative to the complete vote at 28. Write, read and total are seconds. The write happens once per article. The entries after the change forecast all keep twelve positions changing after layer 24 unless marked otherwise.

| Method | Of 509 | Of 190 | Fixed | Lost | Write | Read | Total | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Full, 36 layers | 395 | 130 | 27 | 17 | 374.32 | 206.00 | 580.32 | Yes |
| Raw answer at 28 | 378 | 129 | 12 | 19 | 288.76 | 160.24 | 449.00 | No |
| Vote at 20 | 218 | 73 | 23 | 190 | 203.08 | 114.96 | 318.04 | No |
| Vote at 24 | 363 | 115 | 30 | 52 | 246.34 | 137.81 | 384.15 | No |
| Vote at 28 | 385 | 130 | 0 | 0 | 288.76 | 160.67 | 449.43 | No |
| Change forecast at 28 | 391 | 130 | 22 | 16 | 288.76 | 160.28 | 449.05 | Yes |
| **Differential effect** | 382 | 126 | 4 | 7 | 288.76 | 144.48 | 433.24 | No |
| Question structure | 385 | 128 | 4 | 4 | 288.76 | 142.45 | 431.21 | No |
| Question structure, 24 active | 387 | 130 | 5 | 3 | 288.76 | 145.03 | 433.80 | No |
| Even spacing | 384 | 130 | 2 | 3 | 288.76 | 142.38 | 431.14 | No |
| Last positions | 378 | 126 | 2 | 9 | 288.76 | 142.50 | 431.26 | No |
| Four attention layers | 387 | 131 | 6 | 4 | 288.76 | 143.86 | 432.62 | No |
| One attention layer | 382 | 128 | 4 | 7 | 288.76 | 143.08 | 431.85 | No |

### How much did the choice of score matter?

The differential selector agreed with four-layer attention on 493 questions. Of the 16 disagreements, it fixed five answers, lost ten and changed one wrong answer into another. The net effect was **−0.98 percentage points [−2.40, +0.40]**. Among the difficult cases it fixed two and lost seven, **−2.63 points [−5.56, 0.00]**. The attention reader was also 0.62 seconds faster. The claimed advantage of the derivative over attention fails this test. Both selectors preserve most of the computation and neither clears the transfer targets.

The difference was small in each source. These counts describe the composition of the test. The two smallest sources have only one or two articles.

| Source | Articles | Questions | Full | Vote | Four-layer attention | Differential |
|---|---:|---:|---:|---:|---:|---:|
| Slate | 22 | 355 | 269 | 265 | 265 | 264 |
| Long Short | 6 | 104 | 84 | 80 | 81 | 80 |
| Free Souls | 2 | 31 | 26 | 25 | 25 | 24 |
| Open Access | 1 | 19 | 16 | 15 | 16 | 14 |

### How confident can we be in the benefit?

We resampled whole articles together with all their questions, 10,000 times. These descriptive 95% ranges preserve pairing on articles and omit variation across devices or new training runs. Accuracy differences are in percentage points. The time ratio divides the control's cost by the candidate's.

| Candidate against control | Overall gain | Difficult gain | Read ratio | Total ratio |
|---|---:|---:|---:|---:|
| Differential against full | −2.55 [−4.83, −0.19] | −2.11 [−5.83, +1.69] | 1.426 | 1.339 |
| Differential against vote | −0.59 [−1.81, +0.60] | −2.11 [−4.50, 0.00] | 1.112 | 1.037 |
| Change forecast against full | −0.79 [−2.00, +0.39] | 0.00 [−3.09, +2.81] | 1.285 | 1.292 |
| Change forecast against vote | +1.18 [−1.18, +3.50] | 0.00 [−3.90, +4.30] | 1.002 | 1.001 |

The change forecast saved **131.27 seconds** against the full model, including writing each article. Its lower accuracy limits fall below the required −1 point. No result here demonstrates a reliable doubling at the required quality.

The differential selector qualified in [143 draws](../results/elm_challenge.csv). In 809 draws no alternative met both references' requirements. Reselecting the [fastest qualifying alternative](../results/elm_winners.csv) among the other readers gave a read ratio of 1.109 [0.984, 1.428] and a total ratio of 1.036 [0.995, 1.342] on the 9,191 draws with an alternative. The ratios use all available comparisons including draws where the primary failed on quality. The observed comparison uses the change forecast.

### Could more reuse change the conclusion?

The suffixes had 45,475 tokens in total. Running all of them to depth 28 requires 1,273,300 updated positions across the blocks. Freezing after 24 cuts this to 1,115,832. Counting the residual projections and scoring work as well as model computation gives 149.33 trillion principal multiply-accumulates instead of 168.83 trillion. Both use the same 10.46 GiB for 97,910 article positions in aggregate. The study loads one article at a time.

Even if the final four blocks on the questions cost nothing, the first 24 would still account for 24/28 of the original position updates. The actual time also depends on the device. Independently, at the measured rates, $t$ repetitions with new questions like these cost $288.76 + 144.48t$ seconds for the differential selection and $374.32 + 206.00t$ for the full model. The first cost exceeds half of the second both at setup and per repeat. [No positive amount of reuse](../results/elm_crossover.csv) reaches 2× against the full model or against the change forecast. To get there the reader would need to reduce the work **before** the last few layers.

## What the timing includes

Each article was independently written at depths 20, 24, 28 and 36. We charged the appropriate full writer time to every method. Between one and eight new requests were processed together, with the methods shuffled separately for each group. The reader clock includes the decision calculation, the extra projections, the remaining layers, readout and device synchronization. The 36-layer reference uses the projection onto the four needed letters. Common model startup, preparing input token IDs, loading the inputs, waiting to form a batch and checking the output are outside those clocks.

The [training release of QuALITY](https://github.com/nyu-mll/quality) supplied the 31 transfer articles. They were reserved for this comparison. One additional article went only to a pilot. Released weights could have seen this material. The earlier attempt stopped on the first group when a grouped interface lacked support for the raw projection at layer 28. We [fixed the missing branch](../ELM-BASELINES.md) and restarted before recording any article or scoring any answers.

The implementation checked the shared prefix entries for exact equality. In the first group on each article it also replaced the content of other questions, alternating which ones were changed, to detect cross-question effects. All [isolation and accounting checks](../results/elm_transfer_receipts.csv) were performed separately from the timed calls. These checks cover the tested inputs. They cannot establish that the model understood every article or would produce a faithful free-form summary.
