# Can a short read recover context from outside the window?

**Training helped. The specific advantage of the differential equation remains uncertain.** Given the same four locations and 48 source tokens at each one, the trained reader with transported context scored 80.60 F1. The released reader scored 79.04. A trained reader with simple averages scored 80.44. The biggest obstacle was what the short reads could produce, even with perfect selection.

[Mechanism](../OUTSIDE.md) · [Training](../OUTSIDE-LEARN.md) · [Locked tests](../OUTSIDE-PRICE.md) · [Proof](../THEORY.md#544-how-much-of-a-line-can-cross-a-cut) · [Scores](../results/outside_scores.csv) · [Contrasts](../results/outside_effects.csv) · [Reproduce](../REPRODUCE.md)

## Transfer through the edges of a quotation

Read the collection once to obtain a contextual code for every source position. A cheap pointer sees the question and locates a promising quotation. Keep the question intact. Give the reader the nearby words and a message from each cut edge. For each of two scales, the left message contains a weighted sum of omitted words on the left. Transport it through the retained interval with exponential decay. Do the corresponding calculation from the right. Every visible word now has a feature from the outside.

Two messages per scale reproduce the entire specified linear contribution exactly in real arithmetic. The [GPU check](../results/outside_audit_gpu.csv) differed from direct weighted sums by at most $1.11\times 10^{-6}$ for the transport. This is an accuracy statement about the input features. The nonlinear reader still needs to decide how to use them.

We trained four readers on 74,546 question and source pairs per pass. Each had two exits at depths seven and twelve. Each selected its third pass on the separate tuning sample. The four fits took 1,171 to 1,186 seconds each. The two outside-message designs each had about 21.58 million trainable parameters plus a shared frozen word lookup. The simpler trained alternatives used either local context features or the displayed tokens alone. All used teacher as well as annotation targets. We used one run per design.

## Matched test at the chosen width

The inspection set contains [3,072 questions in 48 articles](../results/outside_groups.csv). Each answer is an extract from one of the purchased sources. Multiple-source selection uses weights chosen on the separate tuning set. Entries are word-overlap F1 points.

| Reader given 48 source tokens | First source | Four sources | Eight sources |
|---|---:|---:|---:|
| Original model, depth 12 | 77.23 | 79.04 | 79.15 |
| Trained on cuts, depth 12 | 77.36 | 80.36 | 80.58 |
| Local features, depth 12 | 77.38 | 80.31 | 80.52 |
| Outside averages, depth 12 | 77.37 | 80.44 | 80.61 |
| **Transport, depth 12** | **77.65** | **80.60** | **80.73** |
| Outside averages, depth 7 | 72.98 | 74.84 | 74.95 |
| Transport, depth 7 | 72.79 | 74.75 | 74.84 |

At four sources and depth twelve, the gain over the original reader was **+1.56 points [0.58, 2.58]**. Against averages it was **+0.15 [−0.27, 0.56]**, against local context +0.28 [−0.20, 0.79] and against plain training +0.23 [−0.34, 0.82]. At the early exit averages led transport by 0.09 points. Only the comparison with the original on four passages cleared zero in the ten simultaneous tests. We resampled articles 20,000 times and held the fitted models and other choices fixed. Earlier designs have used these questions.

## What makes a perfect selector fail?

In the next table use the depth-twelve transport reader on the same first four sources. The last column credits the best of its four proposed extracts on every question using the answer key. The width counts source tokens. Work includes the question and delimiters and is measured before padding.

| Width | Mean tokens read | Annotated source present in eight with an endpoint hidden | F1 | Best possible choice among the four replies |
|---:|---:|---:|---:|---:|
| 32 | 190.83 | 369 of 2,978 | 77.36 | 80.37 |
| 48 | 254.35 | 215 of 2,978 | 80.60 | 83.38 |
| 64 | 316.51 | 164 of 2,978 | 81.36 | 84.15 |
| 96 | 435.38 | 83 of 2,978 | 83.14 | 85.77 |

The original eight long reads took 1,434.30 tokens per question and scored 84.94. Their recalibrated variant reached 85.61. Even the best choice of the four 48-token replies falls below 83.94, the one-point threshold for the original reference. Allowing all eight short replies takes the informed limit to 84.40, still below the recalibrated threshold of 84.61. These are exact limits for choosing among these observed extracts. Other window locations, returning a new phrase and requesting a complete reading can change the limit.

A second barrier concerns the [60 questions](../results/outside_groups.csv) whose annotated source ranks fourth through eighth after applying the pointer. The original eight long reads scored 62.65 in this group. Recalibration raised overall F1 but reduced this group's score to 56.02. The 48-token transport design with eight recalibrated reads gave 34.31. Protecting only the overall average would hide the failure.

## Can the reader tell when to go back?

For 48-token transport at depth twelve, the [endpoint classifier](../results/outside_signals.csv) placed 20.49% of its probability on an endpoint lying outside the window but inside the correct source. Across all eight candidate sources that event occurred only 0.83% of the time. Even when the most probable class was left or right, only 3.75% of those decisions corresponded to an actual outside endpoint. The 49,152 endpoints include both endpoints for every candidate. Training on one positive and one competitor per question, the soft targets and the much larger number of wrong sources at evaluation can all matter.

[Another look](../RECHECK.md) can ask which source deserves a full read after seeing the short reply. Its practical test must charge for the preparation, pointer, decisions, padding, repeated reads and the return of the actual source words. The token table alone says nothing about a speed ratio in seconds.

[All widths and answer ceilings](../results/outside_grades.csv) · [Calibration parameters](../results/outside_prices.csv) · [Fit traces for transport](../results/outside_fit_decay.csv) and [averaging](../results/outside_fit_average.csv)
