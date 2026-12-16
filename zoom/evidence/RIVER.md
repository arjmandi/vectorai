# Can we afford to inspect only the paragraphs that might change the answer?

**16 December 2026.** [Scientific question](../RIVER.md) · [Decision menu](../RIVER-MENU.md) · [Theory, §§489–492](../THEORY.md#489-one-reveal-and-two-display-boundaries) · [Related encoder test](RAPID.md) · [All measured results](../results/river_test_quality.csv)

**Reading five paragraphs more carefully approached the completion score of reading 512.** The chosen adaptive reader averaged 5.17 deeper observations, spent 2.98 ms and completed 658 of 1,953 requests. Making all 512 deeper observations completed 659 in 7.58 ms. But a simpler positional reader also completed 658 and needed just 2.03 ms. The high cost of the first search limits what smarter purchasing alone can save.

## What was the question?

We asked for one ordered list of eight paragraphs with their text, including a useful first three. A static score ranks the 512 candidates. For some items a deeper interaction between question and passage words can replace the score. Unread items stay eligible. We used the same proposal procedure and scoring model whether we inspected one item or hundreds. The separate positional controls can use a smaller list and a different score with no deep observations. The strongest comparator uses all 512, the original question encoder and relative features across candidates.

The heat equation gives a value for revealing a score just below or above a display cutoff. We sum the expected change in the mean of the top three and the mean of the top eight. The paid batch is chosen before its scores arrive. This is a one-step rule with a common purchase decision, without assuming that relevance equals the new numerical score. The related stopping theorem covers future choices only under independent, conditionally unbiased observations. We tested the assumptions separately.

## What came back?

Each of the 45 policies received all 1,953 raw questions twice in reversed randomized order. Every call included query processing, candidates, observations, sorting and the returned paragraph bytes. The two passes agreed on all answers and work counts. Across the [twelve checks](../results/river_test_parity.csv) against previous or ordinary rankings, every ordered eight agreed. [Pilot](../results/river_pilot_parity.csv) tree predictions agreed exactly on the same features. The largest new local feature discrepancy was 0.000000321 or less. This is a new timed run on the same familiar books with development choices made on eight other editions.

| Reader | Hit at 3 | Complete at 8 | Complete count | Mean ms | Deep checks |
|---|---:|---:|---:|---:|---:|
| Original full scan | 83.14% | 33.37% | 626 | 17.31 | Whole book |
| Original 128 shortlist | 83.19% | 33.08% | 618 | 10.05 | 128 |
| Static refit | 84.33% | 34.38% | 649 | 2.17 | 0 |
| First 32 deeper | 84.57% | 35.09% | 661 | 3.26 | 32 |
| All 512 deeper | 84.57% | 34.98% | 659 | 7.58 | 512 |
| **Selected heat rule** | **84.25%** | **35.01%** | **658** | **2.98** | **5.17** |
| Rank-dependent uncertainty, best development quality | 84.52% | 35.12% | 662 | 3.25 | 21.21 |
| Midpoint bound, lower development cost | 84.52% | 35.06% | 661 | 3.08 | 8.73 |
| Midpoint bound, best development quality | 84.43% | 35.22% | 664 | 3.16 | 14.02 |
| No positional pairs, 32 proposals | 82.95% | 33.43% | 630 | **1.85** | 0 |
| With pairs, 64 proposals | 83.97% | 34.94% | 657 | 1.92 | 0 |
| With pairs, 256 proposals | 84.16% | 34.95% | 658 | 2.03 | 0 |
| Original model, 512 relative scores | **86.79%** | **36.65%** | **691** | 16.86 | 512 |

Percentages and mean clocks weight the 19 works equally after pooling both editions of *Moby-Dick*. Counts sum individual questions. A hit means at least one source in three. Completion requires every marked source in eight. These are retrievals. Answering the user in words requires another step.

The chosen rule varied between zero and 19 observations. It avoided all deep computation on 213 questions and inspected 732 source positions on average against 50,499 for all 512. It gained 17 complete answers and lost 18 compared with the latter. Versus the 256 positional control, 19 [gained and 19 lost](../results/river_test_switches.csv). In the 509 four-source questions it completed **five**. The simpler positional alternative completed seven. The strongest model by aggregate coverage completed three.

## What can we claim?

* Against the original 128 shortlist the chosen reader improved by 1.07 and 1.93 points and ran **3.37 times as fast**, with adjusted time interval 2.39–4.47. The lower quality limits are −3.26 and −0.25 points. Completion passes the declared one-point tolerance. Hit rate fails it. A twofold joint claim needs both. Versus the original full scan the time ratio is 5.81 with limits 4.88–6.93, with the same pattern of quality tests.
* Against 32 leading replacements the time ratio was 1.09 and the adjusted lower quality limits were −1.09 and −0.78 points. Against all 512 replacements the time ratio was 2.54 with interval 1.92–3.39. Against the 512 relative original model, both adjusted upper quality differences were negative. The 30 [paired comparisons](../results/river_test_paired.csv) use 20,000 draws of 19 whole works.
* At matched time, [mixtures of direct alternatives](../results/river_test_mixtures.csv) reached 84.56% and 35.06% separately. Giving only the fixed leading rules the same observation count produced a completion frontier of 34.55%. The adaptive improvement of 0.45 points has a pointwise interval from −0.17 to +1.00. The same comparison against the broad set of alternatives shrinks the point estimate to 0.02.
* The [calibration check](../results/river_test_law.csv) used 999,936 possible deeper readings, without using the unpurchased scores to make the decisions. For the common-width one-step law the expected number of crossings at three was 2,041 versus 1,976 observed. At eight the comparison was 7,118 versus 6,361. The aggregate predicted positive excess at eight was 2,044.77 against 2,063.05 observed. Including drift of the old winners changed the observed hinge sum to **−890.36**. A small global mean discrepancy of +0.0094 can disguise severe conditional bias. No deployment guarantee follows from the stopping theorem.

## How much remains to optimize?

Of the 2.98 ms, 0.18 went to the static query, 2.17 to the first ranking and choice of purchases, 0.63 to the deeper work and final ranking and 0.01 to returning bytes, rounded separately. The p95 measured across requests was 6.46 ms. Even removing all deeper work would leave the first stages more expensive than the positional control. The local observation model and static index together also cost more to keep.

[Inventory](../results/river_test_inventory.csv) puts the prepared records, text and shared files at **1.717 GB** for the selected method versus **0.663 GB** for the positional control. Across twenty editions the writing costs were 55.69 and 25.29 seconds. [Extrapolating](../results/river_test_volume.csv) to 10,000 requests per edition gives 647 versus 425 seconds including preparation. The least-cost direct method within one point of the original full scan on both point estimates projected to 387 seconds. This calculation omits training and is conditional on the observed distribution of requests.

**Decision.** The experiment moves the cost target. Competing with the cheapest fixed service requires about 0.92 ms with the same reference tolerance here. Retain the direct controls. Measure whether a new candidate generator can use the inexpensive book record to get different missing clues and predict what the deeper reader will change.
