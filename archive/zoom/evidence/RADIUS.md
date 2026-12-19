# Let each challenger choose its own width

[Question](../RADIUS.md) · [Models](../RADIUS-FIT.md) · [Development rules](../RADIUS-CHOICE.md) · [Proofs](../THEORY.md#295-what-another-observation-can-add) · [Later ranking test](RIVALS.md)

**Buying the right reply and using it moved in opposite directions.** All second observations used to be complete reads. We allowed crops of 64, 96 or 128 tokens as well. A return must be wider. The first reply can still win, even when it came from the free locator. At a block allowance of 160 tokens per question we bought a reproducible eight-read winner on more questions, then failed to return enough of them.

## What was purchased?

Each of 3,072 training questions provided examples for probability of needing another source, endpoint survival at a given width and human answer credit. We fixed the menu, then used 3,072 different development questions to [choose](../results/radius_selection.csv) among [50,743 configurations](../results/radius_screen.csv). The [saved choices](../output/radius.json) include specialized arms and matched changes of one factor. Eight candidates per question. A purchase can add a correct answer only if it is at the winning address and has the right boundaries. The probability of this joint event sets the primary price. [Independent callback checks](../results/radius_access_test.csv) reissued only the authorized calls. The main arm paid 1,691,099 input tokens over 14,978 calls. These figures exclude retrieval, the opening locator and actual serving overhead.

| [Ordinary replay](../results/radius_test.csv), 10,570 questions | Calls per request | Winner available | Winner delivered | Answer F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| Best fixed challenger width on development, own opener | 1.22 | 9,587 | 9,403 | 84.01 | 18.06 |
| Same opener as variable, complete challenges | 1.16 | 9,682 | 9,443 | 83.88 | 19.46 |
| Variable, raw value per token | 1.51 | 9,642 | 9,206 | 83.95 | 22.80 |
| Variable, rounding near a common price | 1.42 | 9,717 | 9,350 | 84.14 | 23.89 |
| **Variable, integer optimum for fitted bids** | **1.42** | **9,714** | **9,349** | **84.16** | **23.89** |
| Eight full reads, outside the allowance | 8 | 10,570 | 10,570 | 83.44 | 42.26 |

Against the selected fixed-width policy, the variable-width policy gained 1.20 percentage points of availability [0.80, 1.62] and lost 0.51 points of agreement [−0.93, −0.13]. Against the same opening with complete challenges, availability improved 0.30 [−0.08, 0.68] and agreement fell 0.89 [−1.30, −0.50]. The [paired intervals](../results/radius_paired_test.csv) resample articles. This is exploratory reuse of both evaluations. Fixing the opener removes most of the apparent advantage.

The predicted value of wider observations dropped at 5,785 of 79,817 eligible addresses under this opener and price law. The [shape table](../results/radius_shape_test.csv) counts 6,247 strictly dominated actions among 283,460 candidates. The integer solution was within 0.000024 predicted units per question of the fractional upper bound. Rounding changed three admissions and one delivery in its favor on net. The [joint predictor](../results/radius_paired_test.csv) nearly tied the factored approach, with an availability difference of 0.02 points [−0.29, 0.36] in favor of factoring. A more precise allocator is unlikely to repair these losses.

## The same reversal for a human target

Give a reply credit only at the marked source, with one fifth of the credit for having the source plus four fifths for answer F1. The best **available** normalized credit rose from 87.35 to 89.96, a gain of 2.61 points [2.24, 2.97], when we optimized the variable and full menus independently for that criterion. The supported F1 of the actual delivery fell from 82.06 to 79.39, a change of −2.66 [−3.28, −2.11]. These two measures are on different scales. They each compare the same metric between the two systems. The analogous [adversarial changes](../results/radius_paired_adv.csv) were +4.18 and −3.60 points. The normalized oracle provides information inaccessible to the terminal selector.

The [adversarial agreement comparison](../results/radius_adv.csv) also failed. Variable widths made 1,786 winners available on 3,000 questions compared with 1,774 for the selected fixed challenger, but delivered 1,642 versus 1,706. The availability difference of +0.40 points has a 95% interval [−1.15, 1.72]. The agreement difference was −2.13 [−3.48, −0.93].

## Could we protect the difficult answers?

The task of keeping mean F1 and source hit, and hard and late F1, each within one point of eight reads selected 256 tokens on development with a large premium on later candidates. On ordinary replay these numbers were 83.20, 88.21, 42.93 and 63.90, versus 83.44, 88.23, 42.26 and 58.47 at eight. Only 153 hard and 440 late cases contributed to the last two scores. Hard F1's difference had a 95% interval [−4.20, +4.48]. On adversarial questions it was 11.45 versus 16.12. This satisfies a descriptive floor only on the ordinary point estimates.

**Decision.** Continue testing the value of an observation *after* another candidate has competed for the answer. Keep the low-cost price approximation as a comparator. There is no established timing advantage here, and token counts do not measure throughput. The separately locked [service](../RECOVERY-LIVE.md) operates under its earlier rules.
