# Can the reader identify the answer when the right paragraph is supplied?

**Exact start and end positions rose from 559 to 965 out of 1,499 held-back examples.** Training recovered 432 missed spans and lost 26 that the original model had located. The difference is +27.08 percentage points [24.51, 29.69]. This measures extraction inside an answer-containing passage. The [full-article test](../BORAGE.md) separately asks whether the reader can identify the right passage, decline a misleading one and choose which source words to show.

[Source filters](../CUMIN.md) · [Frozen schedule](../CUMIN-TRAIN.md) · [Pairing](../CUMIN-PAIR.md) · [Independent transfer](../GINGER.md)

## What changed

One shuffled pass through 49,942 matched question and passage examples updated the top ten encoder blocks and answer head of [the original MiniLM reader](https://huggingface.co/deepset/minilm-uncased-squad2). The vocabulary, embeddings and first two blocks stayed fixed. The optimization estimates answer boundaries conditional on an answer being present. It omits question tokens, padding and the classification position from normalization. The held-back answers do not train this reader. The schedule specifies using the end of the pass regardless of the intermediate checks.

The original and final models received identical WordPiece IDs. The decoder scores every legal contiguous answer of up to 30 WordPieces by the sum of its two boundary scores. It makes a prediction on every check example. A repetition of the same words elsewhere in the paragraph gets no exact credit. Partial overlap measures shared token **positions** with the chosen answer interval.

| Measure on all 1,499 | Original | Adapted | Difference in points | Paired 95% |
|---|---:|---:|---:|---:|
| Exact interval | 37.29% | 64.38% | +27.08 | [24.51, 29.69] |
| Position overlap F1 | 49.81% | 73.30% | +23.48 | [21.25, 25.73] |
| Start position | 46.03% | 67.91% | +21.88 | [19.28, 24.46] |
| End position | 50.03% | 73.58% | +23.55 | [21.04, 26.10] |

There are 976 normalized title keys. In 10,000 paired draws keep all examples from a sampled title together and divide by the number of examples in each draw. A simultaneous check covering four measures at each of three training stages places the final exact improvement at [23.48, 30.84]. Exact rates after 666, 1,333 and 2,666 updates were 62.51%, 64.11% and 64.38%. Most of this particular improvement arrived early. We did not select a stopping time using these results.

## How much did centering on an answer matter?

On 1,345 uncut passages, exact accuracy rose from 38.88% to 65.28%, a gain of 26.39 points [23.70, 29.10] with 379 gains and 24 losses. On the 154 passages cropped around a known span, it rose from 23.38% to 56.49%, a gain of 33.12 points [24.68, 41.72] with 53 gains and two losses. Difficulty and passage length differ across these groups. That contrast cannot isolate the effect of knowing where to crop.

## Where the information came from

The [input audit](../results/cumin_supply.csv) started with 104,071 [MRQA training examples](https://github.com/mrqa/MRQA-Shared-Task-2019). Uncertain title provenance excluded 27,472. Existing questions, titles and article prefixes excluded 1,440, 20,414 and 625. Short, duplicate or empty records accounted for 2,679. The remaining 51,441 were split by normalized title. All 29,989 training titles were absent from the internal check titles. These filters cannot exclude every alias, paraphrase or pretraining overlap.

The [training receipt](../results/cumin_adaptation.csv) covers 17,745,410 updated parameters, 6,881,062 unpadded input pieces and 7,013,274 padded pieces. The CPU spent 3,322.07 seconds inside the optimization steps during other activity. The update file holds 71,000,280 bytes in addition to the base model. The number excludes data preparation, diagnostics and full-article reads. It cannot be used to calculate savings from serving queries.

**Attribution.** Extra human supervision improved the neural reader without a differential equation. Both the field and the direct alternatives receive this improved observation in the next comparisons. No answer-free passages or hidden distractors were tested here. This result cannot demonstrate semantic zoom, generalization to books, a field advantage or a reduction in end-to-end cost.

[Inputs](../results/cumin_inputs.csv) · [Every optimizer step](../results/cumin_loss.csv) · [Four checkpoints](../results/cumin_checks.csv) · [Paired counts and intervals](../results/cumin_paired.csv) · [Anonymous title totals](../results/cumin_titles.npz) · [Full-article protocol](../CUMIN-READ.md)
