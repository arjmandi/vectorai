# Six constants recovered 162 complete evidence sets

**A change that preserves every exact ranking repaired a large loss in one public reader.** The released full packed scorer found all the annotated paragraphs among its top eight for 464 of 1,953 requests. Adding six identical constants to the vectors raised this to 626, the count from a direct floating-point comparison. One old success disappeared and one new one appeared relative to that direct calculation. The repair improves an approximation. It does not improve the ideal representation.

[Experiment](../GAUGE.md) · [Checks](../GAUGE-CHECK.md) · [Mathematics §§436–438](../THEORY.md#436-a-change-of-coordinates-that-preserves-every-source-address) · [Results](../results/gauge_test_outcomes.csv) · [Paired uncertainty](../results/gauge_test_paired.csv)

## First, separate two meanings of full search

Each question has 32 directions. For each passage and each direction, find the word with the highest cosine similarity and sum those 32 scores. Our reference performs this search over the normalized vectors with binary32 products and binary64 accumulation. The inputs are from [the same earlier book encoder](../VERTICES-MENU.md). The reference cannot restore precision lost when storing the passage vectors. Replaying a previous, differently rounded reference changes five of the 15,624 top-eight addresses.

The [released Col-Bandit wheel](https://pypi.org/project/colbandit/0.1.0/) has a packed scoring stage. Even if every passage is considered, a cheaper integer dot product selects a word before higher precision is used on that word. If different words have different integer scales, that selection may be wrong. The [supplied adaptive algorithm](https://arxiv.org/abs/2602.02827) can also eliminate whole passages. Report agreement with both the packed and the external references. Our data, metric depth and software environment differ from those in the paper. These results concern this particular [wheel, architecture and version](../results/gauge_test_hardware.csv).

## An exact match that loses

Take a query that occurs verbatim as a vector in one passage. Another word in the passage has cosine 0.64693. A second passage scores 0.8. The [numerical example](../results/gauge_example.csv) shows the first passage losing because the 0.64693 word wins the integer test. The derivation shows why increasing the number of bits without restoring the scales cannot, in general, rescue it. No clipping is needed.

Appending the same vector $h$ to unit vectors and renormalizing divides every cosine distance by $1+\|h\|^2$. No ranking changes in exact arithmetic. The [quantizer](https://github.com/roipony/ColBandit/blob/5e259907448d88260ac04e969cc53c141264e663/native/numkong/include/numkong/maxsim/serial.h) uses a sixth-largest absolute coordinate. Put six entries of 0.375 in a new 16-coordinate block and set the others to zero. This fixes the scale whenever fewer than six original absolute coordinates exceed 0.375. Among 5,411,306 passage positions and 62,496 question directions, **none** exceeded this count. At least one coordinate was too large at 4,214 passage positions and 165 question positions. Rounding and clipping can still change winners.

## The same 1,953 requests in 20 editions

Each row uses the requested book. Overlap is the mean fraction of the direct top eight retained. Exact counts the questions with the entire ordered list identical. Complete counts the questions with every annotated source present, with any unlocated source counted as missed. This fixed-depth comparison has no word cap.

| Calculation | Overlap | Exact lists | Complete | Mean words |
|---|---:|---:|---:|---:|
| Direct floating point | 100% | 1,953 | 626 | 1,208 |
| Packed full, unchanged | 46.90% | 0 | 464 | 833 |
| Packed full, five constants | 26.98% | 0 | 249 | 802 |
| **Packed full, six constants** | **98.72%** | **1,264** | **626** | **1,205** |
| Packed full, sixteen constants | 90.98% | 159 | 624 | 1,181 |
| Adaptive, unchanged | 48.25% | 0 | 454 | 851 |
| **Adaptive, six constants** | **97.78%** | **1,205** | **618** | **1,201** |
| Three-byte nominations, direct first 64 | 99.53% | 1,890 | 624 | 1,210 |
| Three-byte nominations, direct first 128 | 99.89% | 1,940 | 626 | 1,209 |

Five, six and sixteen have the **same width and total added squared norm**. Pure normalization and zero padding both leave full overlap at 46.90%. This is evidence for the scale mechanism. The earlier [749 development requests](../results/gauge_val_outcomes.csv) also improved from 172 to 235 complete for packed scoring and from 177 to 233 for adaptive scoring. We selected the transformation after small diagnostic pilots and fixed it before inspecting those development results.

Weight the 19 independent works equally, grouping two editions of the same story. With 20,000 paired draws and 12 simultaneous comparisons, six raised overlap by 51.55 points [49.08, 53.85] over unchanged packed scoring and 49.46 [47.52, 51.30] over unchanged adaptive scoring. Complete evidence rose by 8.63 [6.52, 10.66] and 8.62 [6.61, 10.55] points. Against sixteen, both overlap improvements remain clear and neither evidence gain does. Books used repeatedly for experiments cannot establish out-of-domain generalization.

The two versions cleared the 95% overlap target. Under the additional four comparisons to the external reference, full completion changed by +0.01 points [−0.17, +0.23] and adaptive by −0.43 [−1.03, +0.04]. The latter lower endpoint narrowly misses the one-point quality tolerance. For the 509 requests asking for four sources, **each** of direct, unchanged, repaired and first-64 scoring completed only one. Recovering a reader's behavior leaves its original evidence problem intact.

## Did dropping passages help?

The unchanged adaptive calculation agreed with its own packed reference at 85.16% and the external one at 48.25%. It discarded 336 direct-reference addresses that its packed scorer had recovered, yet restored 547 that the packed scorer missed. With six constants those numbers became 155 and eight. Agreement with the corresponding packed reference rose to 98.98%. Measuring only this latter agreement would hide part of the original problem.

| Adaptive parameter after the repair | Overlap | Complete |
|---|---:|---:|
| 0.05 | 64.59% | 504 |
| 0.10 | 86.37% | 584 |
| **0.20, specified default** | **97.78%** | **618** |
| 0.40 | 98.65% | 626 |
| 1.00 | 98.72% | 626 |

At 0.20 the library reported mean coverage of 49.62%. That is a workload measure. Input width rose from 96 to 112. Summed packed data grew from 2.67 to 3.11 GB across the 20 books. The adaptive implementation holds a second flat copy, bringing the two payloads together to 5.31 and 6.18 GB. The simple shortlist controls are numerical replays, and simultaneous workloads affected the recorded durations. This table establishes no speed record. An implementation with an explicit scale could omit the six constant products completely.

[Geometry](../results/gauge_test_geometry.csv) · [Payloads](../results/gauge_test_charges.csv) · [Trace](../results/gauge_test_work.csv) · [Numerical audit](../results/gauge_test_numerical.csv) · [Independent model and task](../ARGUMENT.md)
