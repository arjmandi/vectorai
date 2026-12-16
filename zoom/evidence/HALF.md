# Can we teach a reader to stop at six layers?

**Teaching helped, and six layers still lost substantial quality.** On the same ten folds of the [unseen-relationship task](ABSENCE.md) the smaller reader improved from 55.38 to 58.26 official F1 by learning from a twelve-layer teacher. Its teacher achieved 66.06. A separate six-layer model taught to identify a single quotation reached 59.00. The [adaptive half-budget reader](EXITS.md) reached 59.61. None came within one point of the full model.

[Protocol](../HALF.md) · [Derivation](../THEORY.md#376-teaching-every-possible-set-of-quotations-in-linear-time) · [Decisions](../results/half_grade.csv) · [Intervals](../results/half_effects.csv) · [Replication](../REPRODUCE.md#cp-teach-a-six-layer-answer-model)

## The transfer experiment

The reader receives a question about a relationship and a source sentence. It must identify all the requested values or give an empty answer. In each fold, the test relationships differ from those used to fit the model or set the refusal threshold. There are ten folds, 120,000 test occurrences and 104,022 distinct inputs under the earlier normalization. The same 120 relationships appear twice each in the test roles. We grouped both appearances when estimating uncertainty. Earlier results were known when this follow-up was designed.

Remove half of the blocks from the same pretrained reader, keeping blocks 1, 3, 5, 7, 10 and 12. Fit the remaining blocks for two passes. Compare the first annotated start and end against sets of disjoint quotations. Teach both versions with the corresponding twelve-layer model, and compare with ordinary fitting from the labels. In the set version the teacher can distribute probability over exponentially many possible answers. The [linear calculation](../src/half.py) transfers this distribution by the expected number of times a path uses each start or end. The student never receives the teacher's answer on a development or test input.

## What changed for readers?

Official F1 is the mean of ten fold scores. It requires the complete normalized word set for a correct positive. Correct answer or refusal gives equal credit to an exact positive and to correctly withholding a reply on a negative. The official evaluator and local code agreed on the four smaller models in all folds to within $2\times10^{-16}$.

| Model | F1 | Correct positive out of 60,000 | False positive out of 60,000 | Correct answer or refusal |
|---|---:|---:|---:|---:|
| Six layers, endpoints | 56.62 | 33,833 | 10,958 | 69.06% |
| Six layers, sets | 55.38 | 33,052 | 12,435 | 67.18% |
| Taught endpoints | 59.00 | 35,473 | 10,892 | 70.48% |
| **Taught sets** | **58.26** | **35,971** | **13,903** | **68.39%** |
| Twelve layers, sets | 66.06 | 40,673 | 11,610 | 74.22% |

Teaching the set reader gained 2,919 correct positive answers and cost 1,468 additional false positives. The endpoint model refused more often. Requiring all words in the correct order gave 68.15% correct or correctly withheld for taught sets and 70.37% for taught endpoints. Restricting to distinct inputs yielded F1 of 59.69 and 60.29 respectively. On the 1,434 cases with multiple marked values the taught set model scored 15.79 F1 versus 1.94 for taught endpoints. The same ability to return multiple values was useful in the twelve-layer reader. Absolute performance in this subgroup remains low.

| Taught sets minus comparator | Difference, F1 points | Adjusted 95% interval |
|---|---:|---:|
| Plain sets | +2.88 | +1.48 to +4.43 |
| Plain endpoints | +1.65 | +0.09 to +3.18 |
| Taught endpoints | −0.74 | −1.75 to +0.29 |
| Adaptive half budget | −1.35 | −3.42 to +0.73 |
| Full sets | −7.80 | −10.76 to −5.32 |

The sixth primary contrast, correct answer or refusal against full sets, was **−5.83 points [−7.77, −4.09]**. The table uses 5,000 paired property resamples and the planned six-comparison correction. The adaptive route's large gain against mixtures of its own fixed exits shrinks to 0.61 F1 points on the observed means when compared with the best separately taught six-layer model. That is a descriptive comparison. It does not establish that the adaptive option wins.

## Costs

The full and reduced models use twelve and six blocks on the same tokens. The reduced model retains 10,845,698 trainable and 11,720,448 frozen parameters. The shared input table remains. Across folds, producing both sets of teacher targets took 4,271 seconds and stored 258.88 MB. Teaching the set version took another 13,812 seconds of training across ten folds. These are elapsed times summed across independent, sometimes concurrent CPU runs. They exclude fitting the original teachers. Inference uses only one fitted model per request. A [separate timing](../experiments/half_clock.py) charges for tokenization, loading, deciding, decoding and returning addresses. A factor of two in token layers is not a twofold reduction in total service time.

## Time to answer a different question on every call

[Totals and uncertainty](../results/half_test_times.csv) · [Checks of both orders](../results/half_test_details.csv) · [Block times](../results/half_test_service.csv)

We ran the same 10,000 distinct first-fold requests in two passes, reversing the seven readers on the second pass. This is a separate subset of the overall study. It includes 5,407 positive questions and 4,593 negatives. Starting with local files, we paid to load each model, process requests in groups up to 512 on two CPU threads, find the spans, extract the text and serialize the replies. Across all **140,000 replies**, the actual words and character offsets matched their saved predictions, as did the counts of layers used.

| Reader | Total seconds | F1 | Correct answer or refusal | Replies changed from full sets |
|---|---:|---:|---:|---:|
| Full sets | 52.22 | 69.83 | 76.35% | 0 |
| Full endpoints | 51.97 | 69.37 | 76.03% | 894 |
| Adaptive half | 29.07 | 64.97 | 73.11% | 1,610 |
| Taught endpoints | 26.75 | 61.82 | 70.69% | 2,245 |
| Taught sets | 26.70 | 60.65 | 67.13% | 2,500 |
| Plain endpoints | 26.68 | 59.79 | 70.34% | 2,535 |
| Plain sets | 26.72 | 56.95 | 65.55% | 2,812 |

The **51.97-second** full endpoint reader was the cheapest to stay within one point of both full scores. Its time divided by the taught set time was 1.95× [1.94, 1.96] on the paired block resampling. The taught set reader used exactly half the token layers yet failed both quality checks. The adaptive route spent almost the same number of useful token layers and had to make extra decisions and process more padding. For 2.37 seconds more across all 10,000 calls it recovered 4.32 F1 points. Even that left a deficit of 4.86 points to full sets. The much smaller adaptive advantage in the ten-fold table above is a warning against generalizing from the first fold.
