# How much evidence does a finer response field require?

[Question](../LANTANA.md) · [Reading plan](../LANTANA-READ.md) · [Feature plan](../LANTANA-FIELD.md) · [Source checks](../results/lantana_inputs.csv) · [Block charges](../results/lantana_blocks.csv) · [All five menus](../results/lantana_cost.csv)

One answer can depend on a single qualification. Two answers with the same final probability may react differently when we hide one visible sentence. The new experiment reads the source again after real omissions. A denser interpolation of the same four readings cannot reveal those changes.

## How many independent measurements?

The display stays fixed for each question. Count one evaluation of the grouped English reader for every combination of visible sentences, including the empty and complete view. Keep 7,240 requests even when their text is identical. A repeated observation can be reused only inside the same request. Conditional omissions coalesce adjacent sentences without altering the source text.

| Width | Ordinary path so far | Every subset | Singletons and omissions here | All combinations covered by that shortcut |
|---|---:|---:|---:|---:|
| 48 | 14,466 | 34,398 | 33,220 | 7,060 |
| 112 | 21,439 | 212,830 | 73,400 | 2,276 |
| 224 | 25,109 | 833,426 | 87,742 | 1,784 |

The middle column grows quickly. At 224 words the largest question has 12 visible sentences and 4,096 combinations. The 99th percentile is 1,024. At 48 words 14 requests have no complete affordable unit. Their only reading is the question alone.

## What happens if a user actually expands the answer?

| Through 224 words | Independent evaluations | Unpadded tokens |
|---|---:|---:|
| Ordinary sequence, including question | 25,109 | 2,627,938 |
| Shortcut at the last width only | 87,742 | 9,610,004 |
| Last shortcut and ordinary history | 94,448 | 10,371,594 |
| Shortcut at every width, union within request | 116,665 | 13,094,053 |
| Every subset at every width, union within request | 833,426 | 113,021,007 |

The final shortcut asks for the whole and empty views, single sentences and single omissions. A progressive service must also pay for earlier observations outside that set. With all three levels this still takes **4.98 times** the input tokens of the ordinary reader. Every earlier subset is itself a final subset, so the union in the last row is the full final set. An ensemble additionally needs its other readers. These figures are reader inputs and omit fitting, indexing and other processing.

The short menu is exhaustive on at most three sentences. More generally, [the diagonal responses are exactly recoverable](../THEORY.md#1032-can-two-readings-per-sentence-suffice) if there are no interactions of order three or higher. That condition is a testable restriction on a numerical response function. There is no reason to assume it automatically holds for a language model.

## Reproduction checks

Both input passes rendered the display on its own and matched every local combination to the same words in the full record. They matched the token IDs of the original four widths, with no truncation. The 1,110 development requests contribute a separate 84,304 combinations. Across 11 development and 105 comparison blocks, the longest inputs had 316 and 348 tokens. The complete comparison would use 53,727 batches of 16 with 119,858,432 padded positions. [The implementation](../src/lantana_field.py) passed independent quadrature, synthetic pair interactions, a missing higher interaction and a test that alters unseen scores. These checks do not say whether actual answers improve.
