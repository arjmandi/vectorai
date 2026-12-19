# Let the reader estimate how many answers to expect

**We improved exact F1 from 67.21 to 71.45 on 1,959 public validation questions.** The new reader can show a short list and expand it twice without moving or deleting a single quotation. It can still add a wrong answer to a previously correct list. Across both expansions 133 of 349 additions were correct.

[Question](../TALLY.md) · [Fitting](../TALLY-LEARN.md) · [Locked comparison](../TALLY-CHOICE.md) · [Decisions](../results/tally_selection.csv) · [Validation](../results/tally_scores.csv) · [Uncertainty](../results/tally_effects.csv) · [Expansions](../results/tally_zoom.csv) · [Replication](../REPRODUCE.md#es-fit-the-count-reader-and-freeze-adaptive-depth-decisions)

## What information did the second prediction add?

Consider a question asking which witnesses gave evidence. A likely beginning and ending for one name may also support several plausible longer quotations. This tells us little about the presence of a *second* witness. We let the reader estimate two things from the same words. One part scores where quotations can begin and end. A second part predicts the number of annotated intervals, grouped as none, one, two or three or more. A [recurrence](../THEORY.md#516-separating-the-number-of-intervals-from-their-locations) then gives the probability that a normalized answer appears at least once, accounting for both the counts and the locations. It avoids double counting when the answer occurs repeatedly.

On the training reserve the selected weight on the second forecast was 0.75. This mixes **log** probabilities. The location scores still decide which names to quote, even with full trust in the count classifier. For a fixed snapshot and query, each name has a critical price and an address. Lowering the price can reveal more names without another encoder call.

## Which change explained the improvement?

We began with [RoBERTa base trained for SQuAD 2](https://huggingface.co/deepset/roberta-base-squad2/tree/adc3b06f79f797d1c575d5479d6f5efe54a9e3b4). We fitted the 85,465,362 unfrozen parameters for four passes over 14,116 expanded training questions, with 1,574 others held out by passage. No word was cropped away. For each pass at each of three depths we evaluated 8,230 settings including legal-path controls on the reserve. All final-layer alternatives selected the fourth pass. The model included count supervision even for the ablations below. The ablations test what the extra forecast contributes **at inference**.

| Central decision | Expanded F1 | Multiple-answer F1 | Change of proposed rule versus this row, expanded |
|---|---:|---:|---:|
| **Combine both forecasts** | **71.45** | 70.20 | — |
| Remove count influence, keep settings | 70.66 | 70.29 | **+0.79 [0.05, 1.55]** |
| Use locations only, recalibrate | 70.03 | 69.33 | **+1.42 [0.50, 2.40]** |
| Use classifier alone for count | 71.02 | 69.79 | +0.43 [−0.23, 1.14] |
| Choose one most likely legal set | 70.12 | 70.25 | **+1.33 [0.36, 2.29]** |
| Earlier MiniLM | 67.21 | 66.84 | **+4.24 [2.03, 6.53]** |
| Released SpanQualifier used here | 55.15 | **74.90** | **+16.30 [13.29, 19.54]** |

The 95% limits adjust for ten planned contrasts, using 10,000 paired resamples of the 1,941 passage groups. The classifier without mixing was competitive. The gain over the earlier MiniLM also reflects a larger network and different training. We cannot assign that entire gain to the field.

The primary model got 575 of 653 empty lists, 399 of 653 single answers and 303 of 653 multiple-answer sets completely right. This gives **1,277 correct sets**, 58 more than recalibrated locations alone. On questions with multiple answers the change in exact F1 against the recalibrated method was +0.87 [−0.33, 2.12]. Against MiniLM it was +3.36 [0.03, 6.68]. Against the released specialist it was **−4.70 [−8.13, −1.47]**. For 1,691 questions whose passages do not occur in the expanded training split, the new reader scored 70.70 versus 68.91 for recalibrated locations. On the 525 multiple-answer questions in that group it scored 68.34 versus 72.52 for the specialist.

## How close can we zoom?

| Price | Distinct answers shown across questions | New correct / new incorrect | Precision | Recall | Exact F1 | Partial F1 | Whole sets right |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.575 | 2,210 | — | 75.03 | 67.52 | 71.07 | 80.25 | 1,265 |
| 0.450 | 2,343 | 59 / 74 | 73.68 | 69.35 | **71.45** | 81.05 | **1,277** |
| 0.325 | 2,559 | 74 / 142 | 71.05 | 71.65 | 71.35 | **81.28** | 1,253 |

The [official score check](../results/tally_public.csv) agreed for all three main readers within $1.5\times10^{-14}$ points. A correct empty answer contributes a match. Both denominators count at least one per question. Blank replies contribute no names to the second column. The first expansion completed 19 sets and spoiled seven. The next completed six and spoiled 30. A longer list improved recall but did less well on exact sets. This is a change in **semantic display price**, with the underlying numerical scores held fixed. Neither finer floating-point precision nor an expansion beyond the original passage was needed.

## Where the model still fails

At depth twelve the [four-way count accuracy](../results/tally_calibration.csv) was 79.07% for the interval scores, 84.74% for the classifier and 85.04% for the mixture. Their mean negative log probabilities for the true class were 1.008, 0.522 and 0.522. At depth four the mixture got just 43.08% of counts right. The [adaptive allocation test](RUNGS.md) investigates how many of those early answers can be saved.

This is an exploratory evaluation on the [expanded MultiSpanQA](https://multi-span.github.io/index.html) **public validation** split. There is no private test key here. The official leaderboard uses a different split. Its expanded entries cannot be compared directly to 71.45. Our [specialist replay](DIAGONAL.md) uses the available checkpoint with different training, tokenization and truncation, and uncertain overlap with these passages. The comparison describes one released model under these conditions.

[Arithmetic checks](../results/tally_gpu_short.csv) on all paths of small examples matched independent derivatives to within $9\times10^{-7}$ in both groups of scores. Initial start and end maxima for eight short questions matched [the original model](../results/tally_base.csv) in all 16 cases at both precisions. The four passes had no overflow retries and required 3,532 updates, [about 57 minutes in training](../results/tally_fit.csv). The [saved validation pass](../results/tally_observed.csv) used 578,656 padded pieces at 27.14 seconds. This is one batch computation, excluding full service costs. It establishes no latency advantage.
