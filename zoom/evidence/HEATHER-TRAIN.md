# Can rounding explain a different choice of evidence?

[Question](../HEATHER.md) · [Frozen measurements](../HEATHER-READ.md) · [Proof](../THEORY.md#1045-which-attention-choices-cannot-change-when-the-record-is-rounded) · [Fitting inputs](../results/heather_train_pack.csv) · [Measurements](../results/heather_train_read.csv) · [Repeat](../results/heather_train_repeat.csv) · [Recount](../experiments/heather_round.py)

**Once in 5,760 choices.** Five passages competed for each question. We asked which word scored highest, using eight scoring rules on 720 questions from the 24 fitting books. Only one winner changed when we rounded the features for storage. For 5,748 choices the stored numbers alone prove the same word had to win before rounding. For the other twelve we can check the original measurement. Eleven retained the same winner. The changed one used a difference of two measurements.

This answers a numerical question about the reader already running when the project was reviewed. We did not open the evidence labels. The 5,760 decisions concern the **same 720 requests**. There is no finding here about whether the selected words are useful, or whether the ranking transfers. The development and comparison sets are outside this report.

## What was measured?

The [four-bit Qwen3 reader](../../bookfield/data/llm.json) processed 2,346 distinct passage locations. Each got a neutral instruction and separate branches for its actual questions. Each of the 3,600 pairs measures a change in attention, using two probes and four groups of layers. For the three grid sizes, take the normalized geometric interpolant of the two measured distributions within each head. Its internal values follow from a formula. This is a path between observations. A second model did not draw the interior.

| Rule for ranking a word across the five passages | Certified unchanged out of 720 | Changed |
|---|---:|---:|
| Raw question attention | 718 | 0 |
| Question minus neutral attention | 714 | 1 |
| Mean positive increase | 720 | 0 |
| Symmetric contrast | 719 | 0 |
| Excursion with 2 intervals | 720 | 0 |
| Excursion with 4 intervals | 719 | 0 |
| Excursion with 16 intervals | 720 | 0 |
| Average over the path | 718 | 0 |

For this comparison only, average the request probe over the four layer groups and multiply by the passage token count. Preserve the saved passage and word order for ties. A separate check **within** a single passage compares the pre-storage channels without the neutral subtraction. Of 3,600 pair leaders each, one changed for positive increase and one for the 16-interval excursion. None changed for question, neutral or integrated attention. A local change may never win across passages.

## How large was the numerical error?

The collection contains 903,668 words counting each location once, 1,476,093 counting each question's five passages. Add one outside entry per pair and take 64 coordinates per entry. Scaling by 512 before storing in half precision gave 94,700,352 measured values and 172,523,076 bytes in the archived arrays including their addresses. Of those measurements 1,129,214 were zero already and another 851,959 rounded to zero. Relative Euclidean error was 0.01697%. Mean absolute error was $1.71\times10^{-7}$, with maximum 0.00024415 rounded up. The largest error in total probability was below 0.000328. Every value passed the coordinate bound. The stored arrays are specific to the fitting questions. This size is **not a reusable book compression ratio**.

A second process opened all 24 records, checked their inputs and integrity, and repeated one hash-selected pair per title with the opposite suffix order. All 594,752 repeated coordinates matched the pre-storage hashes, with identical stored values. Those 24 checks took 93.43 seconds in a separate pass.

## Where the time went

| Work | Seconds |
|---|---:|
| Shared passage prefixes | 7,993.02 |
| Neutral suffixes | 754.68 |
| Question suffixes | 1,152.77 |
| Calculate the field and reduce to words | 107.72 |
| Cast, audit and prepare scores | 7.42 |
| Close and reopen records | 9.48 |
| Complete measured book loops including overhead | **10,028.52** |

This uses MLX 0.27.1, a warm model after 1.42 seconds loading, 1,240,785 input positions and peak reported device memory of 4.20 GB. An independent negation experiment shared the device. Retrieval, final choice tallies, model fitting and producing an answer are outside these clocks. This is a breakdown under load, unsuitable for comparing independent services.

With all other measured stages held fixed and additive, even **zero time for the field** would give at most $10{,}028.52/(10{,}028.52-107.72)=1.011$ times the throughput. The shared prefix alone used 79.70% of the time. This conditional limit applies only to speeding up this one stage of this particular chain. Changing what the record lets us skip is a different hypothesis.
