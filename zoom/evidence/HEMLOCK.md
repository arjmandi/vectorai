# The fastest schedule used more arithmetic

[Timing plan](../HEMLOCK.md) · [Frozen choice](../results/hemlock_choice.csv) · [All medians](../results/hemlock_summary.csv) · [Paired uncertainty](../results/hemlock_paired.csv) · [Individual passes](../results/hemlock_check_runs.csv)

**Sorting twice reduced the measured time from 6.95 to 4.16 seconds, a 1.67× speedup.** On 1,024 questions with a supplied source and rival the reader got 88.42 answer F1 against 89.20 for the original full reader and 89.85 for the adapted full reader. It met the two observed quality limits against the original. It missed the speed target and fell outside the one-point F1 allowance against the adapted reader.

## From the prepared question and book features to a returned address

On each pass start with the resident reader, token IDs, question codes and document codes. Recompute the learned forecast of influence, diffuse the context signal, allocate the positions, execute all the selected layers, find legal answer endpoints and choose the source. These costs include transfers and device completion. The time excludes fitting, tokenization, original encoding of the supplied codes, open retrieval, slicing the text at the returned address and evaluation against human references. This is a timing comparison of the reader at a defined interface. The full readers need only token IDs.

Separate preparation for the forecast on the second group took 1.59 seconds from stored features, including loading its weights. Its document codes occupied 97.20 MB and its question representations, term vectors and gates occupied 108.33 MB for the available split. This is in addition to the identifiers and offset arrays. Even if those initial encodings were free, charging the setup once would change 1.67× to about 1.21× for one batch of 1,024 questions.

The [first group](../results/hemlock_tune_runs.csv) chose the fastest of four versions of the same selected reader. We then used that single choice on the second group. Both groups used four warmed passes with each ordering followed by its reverse. The half precision MLX reader ran on this machine in groups of 32 with widths rounded to eight. All filtered variants use the previously adapted reader, seven sixteenths of passage work and [two final messages](POPLAR.md).

## Second development group

| Implementation | Dense operations, trillion | Median seconds | Range | F1 | Source |
|---|---:|---:|---:|---:|---:|
| Full original | 8.432 | 6.950 | 6.888–6.980 | 89.20 | 96.00% |
| Full adapted | 8.432 | 6.952 | 6.822–7.007 | 89.85 | 97.17% |
| Full original, compact | 8.181 | 7.100 | 7.022–7.150 | 89.20 | 96.00% |
| Same order, rectangular | 5.204 | 4.728 | 4.676–4.770 | 88.44 | 96.39% |
| Same order, compact | 4.059 | 4.199 | 4.156–4.280 | 88.44 | 96.39% |
| **Sort twice, rectangular** | **4.237** | **4.162** | **4.097–4.203** | **88.42** | **96.39%** |
| Sort twice, compact | 3.981 | 4.218 | 4.140–4.283 | 88.42 | 96.39% |

Operations count the reader's matrix multiply-adds, including the attention products. The compact version gathers and scatters real rows on either side of rectangular attention. Fewer multiply-adds can cost more time. The ranges of the three fastest schedules overlap. The result establishes their medians for this run, with no claim about the ordering on a different device.

The chosen filter took a median 0.263 seconds to calculate the forecast, 0.109 seconds for selection and planning, 3.761 seconds to execute the reader and move its states, and 0.024 seconds to finish the decisions. The join of intermediate batches alone took 0.017 seconds. These are separate medians. Subtracting the difference between the total and reader medians from the half-time target leaves 3.07 seconds for the reader. Any extra setup would lower that allowance. Even the whole 3.47-second target is less than the reader alone.

## Reordering affected a real answer

All recomputed forecasts, position choices and [matrix charges](SEQUOIA.md) agreed with the earlier calculations. In the first group the new grouping changed four of 2,048 passage intervals with no change in returned answers. In the second it changed six intervals and one returned answer. All source decisions remained the same relative to the earlier filtered implementation. Half precision evaluation with differently shaped batches is sufficient to affect near ties. The compact version without reordering recovered every previous interval in both groups despite changes in scores.

With 10,000 paired resamples of the 48 articles, the F1 difference from the original full reader was −0.77 points [−2.04, +0.68] and the source difference +0.39 [−0.78, +1.73]. Against the adapted full reader the F1 difference was −1.42 [−2.21, −0.64]. This cannot establish that the loss will remain inside the target on fresh articles. [All article totals](../results/hemlock_articles.csv) and [130 checks](../tests/test_hemlock.py) accompany the [device implementation](../src/hemlock_device.py).
