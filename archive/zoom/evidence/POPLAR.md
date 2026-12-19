# Give a departing word one final transmission

[Original question](../POPLAR.md) · [Layer identity and error bound](../THEORY.md#906-one-final-message-at-the-boundary-of-a-layer) · [All scores](../results/poplar_summary.csv) · [Article comparisons](../results/poplar_paired.csv)

**One last message helped most when we kept very few words.** At a quarter of passage work the adapted reader's answer F1 went from 85.52 to 86.91. The gain was **1.39 points [0.51, 2.32]** for 3.73% additional dense arithmetic. That is a pass on the primary improvement test. It is still 2.29 points below the original full reader. A wider setting narrowed the gap to 0.76 while using under half the unpadded arithmetic, but the batch layout used 61.72% after padding. These estimates do not establish service speed.

## The change

A word with no more updates can still send a key and a value into the next attention computation. Only the surviving positions receive an output. At the first cut a departing word contributes its original embedding and position. At the next cut the departing words can describe what they have learned together with the question in the first six layers. Each departing word sends this final pair exactly once. Nothing needs to be stored for reuse across questions. This intervention requires the original tokens and the earlier position forecast.

The [earlier cropping test](FOCUS.md) already used the [same transition identity](../THEORY.md#160-exact-transition-on-the-rows-that-survive-a-cut). It computed the three projections on the incoming rows and gathered the surviving queries afterwards. Here we project queries only where a word will receive an update. The two cuts use positions chosen separately for each question and passage, including disconnected sets. The extra computation and the outcome of each final message can be measured separately.

We held the original and the adapted reader weights fixed, compared the same 1,024 development questions with a supplied source and rival, and repeated 24,576 earlier decisions exactly in [each](../results/poplar_tune_reads.csv) [group](../results/poplar_check_reads.csv). On the second group, the original unrestricted reader got 89.20 F1 with 96.00% correct paragraphs. The primary comparison uses the adapted reader, the influence selector with diffusion and a quarter budget.

## Adapted reader on the second group

| Fraction of passage work | Drop immediately | First cut only | After six only | Both | Both minus drop, points | Work with both | With padding |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/8 | 79.98 | 80.87 | 81.44 | 82.27 | +2.29 [1.28, 3.41] | 20.70% | 28.79% |
| **1/4** | **85.52** | **85.90** | **86.22** | **86.91** | **+1.39 [0.51, 2.32]** | **31.61%** | **41.32%** |
| 5/16 | 86.23 | 86.40 | 86.96 | 87.04 | +0.81 [0.12, 1.56] | 37.21% | 47.80% |
| 3/8 | 87.66 | 87.57 | 87.79 | 87.79 | +0.13 [−0.60, 0.92] | 42.82% | 54.52% |
| 7/16 | 88.00 | 87.83 | 88.22 | 88.44 | +0.44 [−0.05, 0.96] | 48.53% | 61.72% |
| 1/2 | 88.67 | 88.26 | 88.73 | 88.70 | +0.03 [−0.60, 0.66] | 54.14% | 68.19% |

Work includes the keys and values of departing positions, queries and updates for surviving positions, both attention products and the outcome head. The reference is the corresponding unpadded or padded full read. These are counts of multiply-adds. We exclude the selector, index preparation, text transfer and runtime overhead. Intervals use 10,000 paired resamples of the 48 articles with fixed predictions.

At one quarter the primary reader transmitted 266,111 extra key and value pairs. It picked the right paragraph 95.90% of the time. The original model with the same final messages scored 81.81 F1. That is close to the 81.95 using a [5.60 GB passage cache](ASPEN.md) with the original reader. At the first cut no word has had a chance to see the question through attention yet. At this budget a message just at layer seven improved the adapted reader more than a message just at the beginning, at a smaller charge.

## What was due to the selector?

With both transmissions and a quarter budget, predicted attention at the same per-layer counts scored 82.77. A single ranking with equal depth scored 84.74 and unsmoothed influence scored 85.97. The chosen rule gained 4.14 [2.87, 5.49], 2.16 [1.15, 3.24] and 0.94 [0.16, 1.72] points respectively. These additional comparisons are descriptive. A gain in this setting cannot settle the value of heat diffusion across different tasks, models and widths.

On the first development group, both messages got 88.09 at a quarter and 88.74 at five sixteenths. The latter cleared its quality and unpadded work tests. It missed on the second group. The two settings that met all *observed* quality and unpadded work conditions there used seven sixteenths with a late message alone or both messages. Even with both, the interval for the difference from full reading was [−2.03, +0.68] points. The selection among wider fractions was exploratory. The paired article totals are [available for inspection](../results/poplar_articles.csv).

The [implementation](../src/poplar_device.py) and [83 tests](../tests/test_poplar.py) include a direct comparison between performing a complete update and selecting the outputs versus projecting just the surviving queries. This agreement holds locally. After the cut the next attention layer has less context, and rounding near a tie can still change an answer. Learning from complete legal intervals and reducing wasted padding address different obstacles.
