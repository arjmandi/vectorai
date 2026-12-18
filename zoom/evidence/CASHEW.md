# Can we actually deliver the adaptive answers without reading every passage?

**Yes. On 2,048 questions, the live policy achieved 85.39 F1 with 1,535 full reads. The strongest equal-work mixture scored 81.67.** The paired improvement was **+3.71 [2.63, 4.14]**. The one-point quality and twofold work thresholds both held on this queue. They held together with a positive gain on only **86 of 10,000** resampled queues. The no-loss condition failed on the original queue.

[Deployment contract](../CASHEW-CHECK.md) · [Grading plan](../CASHEW-GRADE.md) · [Inputs](../results/cashew_inputs.csv) · [Earlier simulation](CHERRY.md) · [Paired article comparisons](../results/cashew_paired.csv) · [Joint tests](../results/cashew_joint.csv)

## What ran

One fresh index from 2,020 raw paragraphs, a separate read of each question, and compact wording predictions at one location per question. A short model and a field model predict possible quotations. The live scheduler decides which questions deserve a full read, using only observations already paid for. All predictions have to quote a literal source interval. The service receives neither the earlier retrieval table nor any recorded answers. The weights and opening priorities were learned elsewhere. This is the familiar second queue of 48 training articles. It is an exploratory evaluation.

The [primary receipt](../results/cashew_check_1535_0_audit.csv) records 694 questions answered without a full call. Of the 1,354 with a full call, 172 needed additional checks and none used more than three. The 181 additional calls bring the total to 1,535. Five times the policy returned to the compact suggestion after paying for a full read. All 699 such final answers count. A second build and service reproduced the complete trace. A separate serial scheduler replayed the same choices using paid responses.

## Does the choice of where to spend work matter?

| [Metric](../results/cashew_scores.csv) | Live | Eight full reads | Live minus eight, 95% limits | Live minus shuffled priorities, 95% limits |
|---|---:|---:|---:|---:|
| Answer F1, 2,048 | 85.39 | 86.15 | −0.76 [−1.89, +0.22] | +3.99 [2.93, 4.97] |
| Correct source, 2,048 | 92.24 | 92.24 | 0.00 [−1.05, +1.10] | +0.15 [−0.25, +0.55] |
| F1 when retrieval placed the source late, 77 | 62.60 | 59.29 | +3.31 [−6.68, +11.58] | +5.64 [1.19, 10.29] |
| F1 when the locator placed it late, 27 | 51.32 | 51.72 | −0.39 [−19.68, +15.92] | +7.99 [1.52, 16.88] |

The same allowance with only the opening priorities shuffled scored 81.40. The best single fixed depth under budget scored 70.21 because one full read on every question is unaffordable. The budget-matched 81.67 comparison therefore allows query-independent mixtures. Recompute the fixed frontier within each paired draw. All hard-case comparisons keep the groups defined before deployment. Both hard groups benefited from directing the work versus shuffling it. The wide uncertainty against eight calls prevents a claim of protection.

## Which thresholds held?

The minimum mean full reads of a qualifying direct mixture in the [131,316-policy comparison](MACADAMIA.md) were 1.73435 with no loss and 1.49970 allowing one point. Divide these by the actual mean for the adaptive reader. A ratio above two is useful only at the specified quality. These prices concern **counted reads** and refer to the earlier direct responses. A live qualifying service can change the comparison.

| Full reads | F1 | Largest deficit, points | Strict ratio | One-point ratio | One-point joint pass on this queue | Joint draws, strict / one point |
|---:|---:|---:|---:|---:|---|---:|
| 1,535 primary | 85.386 | 0.760 | 2.3140× | 2.0009× | Yes | 45 / 86 |
| 1,472 | 85.115 | 1.031 | 2.4130× | 2.0865× | No | 27 / 106 |
| 1,504 | 85.285 | 0.862 | 2.3617× | 2.0421× | Yes | 36 / 102 |
| 1,775 | 85.641 | 0.506 | 2.0011× | 1.7304× | No | 7 / 1 |

All four failed strict quality. At 1,472 calls [the earlier eight-location proposal](PANSY.md) had passed the one-point limit. The cheaper [one-location version](../results/cherry_check_scores.csv) had already lost that clearance. The live run reproduced that failure.

For the primary one-point comparison the read ratio interval was [1.261, 3.170]. A positive equal-cost gain held in all 10,000 draws, all four quality floors held in 3,282 and the price ratio reached two in 3,620. Only 86 satisfied all conditions simultaneously. We cannot combine three separate favorable comparisons into a single robust result. These frequencies measure sensitivity to article composition, without a probability interpretation for a new deployment.

## How much work was spent?

[The primary run](../results/cashew_check_1535_0_clock.csv) used 31.27 seconds including 13.36 for writing and reopening, 5.50 for search and preparation, 1.94 for proposals and 10.40 for paid reads. The remaining 0.06 seconds cover scheduling and formatting. The 289,330,967-byte index includes 234,820,096 bytes of additional context. The reader processed 258,765 active and 298,680 padded positions in the full model. Another inference job was active. A [separate comparison](../MACADAMIA-TIME.md) requires fresh rival implementations in controlled order. This measurement is insufficient for the 10,000-request cost target.

After sealing the service, an [independent audit](PECAN.md) made [191 more purchases over 188 questions](../results/pecan_live_1535_0_audit.csv). It verified 15,328,214 full-read assignments across the original 1,535 calls and 15,326,679 assignments in the 10,000 resampled queues. Including its independent index rebuild and reconstruction, this took [another 21.50 seconds](../results/pecan_live_1535_0_clock.csv). None of these later replies could alter an original answer. On average, reallocating at the primary allowance changed the number of full reads for 2.14% of question copies. No draw exhausted its available work. All eight audit paths were replayed, and the primary extension was regenerated.

The [archive check](../results/cashew_drift.csv) found identical retrieval addresses and source leaders but changes to all 2,048 numerical opening bids against the historical measurements. One compact product position changed. Among the primary's paid responses 399 score rows changed with zero full-span changes. In a separate [comparison of common paid addresses](../results/cashew_consistency.csv), the 1,472 run did move one position against the primary. The resampling calculation holds each run's own closed observations fixed. It does not simulate fresh numerical execution for every draw.
