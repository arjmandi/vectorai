# Does directing the same number of reads save time?

[Timing plan](../MACADAMIA-TIME.md) · [Grading plan](../MACADAMIA-TIME-GRADE.md) · [Full clocks](../results/macadamia_check_time_runs.csv) · [Quality](../results/macadamia_time_quality.csv) · [Paired uncertainty](../results/macadamia_time_paired.csv) · [Two versus four limits](CAPER.md)

**Directing 1,535 full reads to the questions most likely to benefit gained 3.82 answer F1 points [2.95, 4.79] against the live fixed assignment. It also took 2.00 seconds longer.** The adaptive policy cleared all four one-point limits. The fastest fixed alternative to clear those limits averaged 20.72 seconds against 16.37 for the adaptive reader, a 1.27× advantage. A competing allowance cleared them in 16.24 seconds. Under the user's two overall measures a fixed method qualified in 15.17 seconds.

## The same 2,048 requests and 2,020 source paragraphs

| Delivered service | Full reads | First, s | Reverse, s | Mean, s | Answer F1 | Source % | Late search F1 | Late locator F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eight per question | 16,384 | 56.18 | 56.24 | 56.21 | 86.15 | 92.24 | 59.29 | 51.72 |
| Proposal alone | 0 | 10.75 | 10.79 | 10.77 | 70.18 | 91.75 | 41.74 | 16.45 |
| Same fixed allowance | 1,535 | 14.35 | 14.37 | 14.36 | 81.57 | 91.75 | 48.55 | 21.83 |
| One per question | 2,048 | 15.15 | 15.18 | 15.17 | 85.50 | 91.75 | 50.19 | 21.83 |
| **Adaptive, primary** | **1,535** | **16.28** | **16.45** | **16.37** | **85.39** | **92.24** | **62.60** | **51.32** |
| Adaptive, smaller allowance | 1,504 | 16.12 | 16.36 | 16.24 | 85.28 | 92.24 | 62.60 | 51.32 |
| Earlier vote | 2,126 | 16.69 | 16.68 | 16.68 | 85.47 | 93.07 | 70.77 | 66.39 |
| Fastest qualifying fixed, four one-point limits | 3,552 | 20.73 | 20.72 | 20.72 | 85.90 | 92.38 | 64.44 | 52.70 |
| Fastest strict alternative | 4,096 | 21.25 | 21.15 | 21.20 | 86.29 | 92.53 | 61.00 | 57.78 |

These are measured runs on a familiar queue. Each service starts from the same raw strings. Each pays its own bill for building and reopening the index, retrieval, proposals, reading, scheduling, returning quotes, exact location checks and formatting. The two hard groups follow [the existing rule](../CASHEW-GRADE.md) and include 77 and 27 questions. A score has to be within the limit against **both** the archived and live eight-read result in each repetition. All 31 alternatives including the primary, the rehearsal and reversed order were specified before measurement. No random assignment was chosen for its result.

## The fastest comparison depends on what must survive

| Requirement, both trials | Other services passing | Fastest, s | Primary passes | Other time / primary |
|---|---:|---:|---|---:|
| No loss, four measures | 3 of 30 | 21.20 | No | 1.296× at lower quality |
| One point, four measures | 13 of 30 | 16.24 | Yes | 0.9925× |
| One point, four measures, earlier families and fixed controls only | 11 of 27 | 16.68 | Yes | 1.019× |
| One point, four measures, fixed only | 5 of 20 | 20.72 | Yes | 1.266× |
| One point, answer and source only | 19 of 30 | 15.17 | Yes | 0.927× |

The [two-clock comparison](../results/macadamia_time_races.csv) holds the primary fixed, even though its 1,504-read variant was cheaper in both repetitions. The internal bill excluding delivery audit overhead gave 16.358 vs 16.235 seconds. The one-point conclusion was the same. With fixed clocks, [CAPER](CAPER.md) reselects who qualifies in every article draw and includes the separate answer-and-source comparison.

## What was reliable?

Using 10,000 paired article resamples of the **delivered answers**, relative to reading every passage, the primary lost 0.76 F1 points [−1.73, +0.23] with unchanged mean source accuracy [−1.04, +1.10]. The 77 late-search cases gained 3.31 [−6.62, +11.58]. The 27 late-locator cases lost 0.39 [−19.68, +15.92]. The most accurate fixed competitor, reselected on each draw without a time restriction, led by 1.34 points [0.46, 2.33]. These intervals allow article composition to vary while keeping the observed assignments. Both strict and tolerant comparisons remain exploratory.

The 3.82-point lead here compares against one actual randomized assignment at exactly 1,535 reads. The earlier [3.71-point gain](CASHEW.md) compares against the best expected quality from a mixture of fixed choices at the same mean work, reselected in each draw. Reallocating the adaptive budget there changes the answers. In that experiment only 86 of 10,000 draws met the quality, relative read count and positive gain requirements together.

## Timing and verification

The primary [spent](../results/macadamia_check_time_details.csv) 6.898 seconds on its index, 2.747 on retrieval and search features, 1.413 on proposals and 5.187 on paid reading. Its 289,330,967-byte index was 5.31× the 54,510,871-byte index of the fastest two-measure fixed alternative. Even free full reading would leave 11.18 seconds at these other measured prices, above the 7.58-second two-measure target.

The [62-run audit](../results/macadamia_check_time_audit.csv) checked 126,976 delivered answers covering 2,488,550 characters. [Reversing the service order](../results/macadamia_check_time_drift.csv) changed no returned text, source, address, reader counts, input or padded sizes. [Shared loading](../results/macadamia_check_time_setup.csv) took 0.229 seconds and warming all 31 services on separate data took 227.24 seconds, outside the per-service clocks. The measurement loop including post-delivery work took 1,163.67 seconds. Other model, fitting and research compute jobs were paused. Ordinary machine activity and lightweight file inspection continued. Two runs cannot establish a hardware timing interval. This smaller queue cannot satisfy the 10,000-request cost target.
