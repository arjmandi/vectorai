# Can we buy the important details as we zoom?

**We recovered the exact three reading lists together on 1,855 of 1,953 requests.** This is 94.98%. One more would have met the empirical 95% target. When asked for eight passages, the live policy opened a mean of 42.76 with the more expensive reader. That was only 0.91% of all candidates. A fixed strategy could match its success at **35.45** reads. The distinction between saving work against exhaustive reading and beating an economical direct alternative changes the conclusion.

[Experiment](../LAST.md) · [Proof](../THEORY.md#427-the-final-possible-mistake-determines-a-stopping-price) · [Calibrated prices](../results/last_prices.csv) · [All outcomes](../results/last_results.csv) · [Work limits](../results/last_limits.csv) · [Paired uncertainty](../results/last_pairs.csv) · [Replication](../REPRODUCE.md#dn-calibrate-simultaneous-recovery-of-three-passage-lists)

## The last relevant rank

Score every paragraph in a novel using a cheap memory. Now someone wants the best three, eight and 32 according to a richer memory. Suppose its first three passages sit at positions 1, 5 and 7 in the cheap order. Any reader opening that list from the beginning **must reach seven** to get all three. Given seven, it can recover the set and order with the richer scores. The last winner supplies both an exact test of success and a lower bound on work.

The actual reader does not know where the winners are. It opens the cheap list in order. It estimates the typical score shift from the first three passages. At each step compare the weakest current winner with the best unopened cheap score, after adjusting for the shift and for how spread out the cheap scores are. The difference can only increase as the reader moves on. If the threshold is small enough that the reader could stop just before the last winner, the rule fails. Check this single value on calibration examples to fit a threshold jointly for all three lists. A separate [batching proof](../THEORY.md#428-parallel-work-without-changing-a-serial-stop) shows how far we can advance at once without crossing any possible stop.

We fitted the prices on 749 questions from eight other editions. The standard rank argument gives a marginal guarantee under exchangeability. Questions from different novels can have different distributions. The measured transfer matters here. We have also seen these questions in earlier studies.

## What reached the reader?

The cheap book is the three-byte word record without the displacement. Its final authority is the [twelve-byte reader](VERTICES.md). Both must be stored. A successful answer means **exactly the same ordered addresses** as if that authority had evaluated the entire novel. The last column independently counts questions with all required sources, followed by the full reader's count.

| Requested | Mean opened | Median | 95th percentile | Mean batches | Exact order | All evidence |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 18.08 | 12 | 51 | 11.50 | 1,930 | 490 / 491 |
| 8 | 42.76 | 34 | 103 | 13.83 | 1,918 | 612 / 615 |
| 32 | 125.75 | 108 | 249.4 | 14.85 | 1,883 | 820 / 822 |

The number opened counts the prefix needed to reach each level. It is not necessary to pay for that prefix three times. The inspected token shares were 1.15%, 2.57% and 6.88%. The largest request for eight reached 390 addresses. On **every** trace the grouped and serial methods agreed on the stop.

For live expansion with this target, every earlier address stayed visible. Its position changed in 21 transitions from three to eight and 33 from eight to 32. Forcing the earlier order reduced exact agreement at eight to 1,904 and at 32 to 1,855. It changed no complete-evidence result at either level. A stable display and an exact new ranking are distinct requirements.

Averaging by work gives 94.97% joint success, with adjusted bounds **92.83% to 96.99%**. The completion change relative to full reading was −0.15 points [−0.39, 0.00] at eight and −0.11 [−0.46, 0.00] at 32. These 20,000 paired resamples group both editions of the same story and adjust for eight primary measures. This covers the incremental effect of stopping after choosing a particular fine reader. Errors already committed by that reader remain.

## Did the live signal reduce work?

| Calibrated rule | Joint successes | Exact at 8 | Mean opened at 8 | Fixed mixture at same success at 8 |
|---|---:|---:|---:|---:|
| Fixed multiple of requested size | 1,850 | 1,909 | 34.00 | 33.00 |
| Cheap score margin | 1,850 | 1,917 | 35.40 | 35.18 |
| One extra batch | 1,852 | 1,908 | 42.38 | 32.73 |
| Live without initial shift | **1,873** | **1,926** | 40.19 | 37.64 |
| **Live with shift** | 1,855 | 1,918 | 42.76 | 35.45 |

The no-shift alternative exceeded the 95% target in this sample. Its advantage at eight came with more inspections than necessary for an optimized fixed mixture. For the primary method the mean difference against the fixed multiple, averaging over works, was **7.77 additional reads [2.28, 13.47]** at eight. At 32 we saved **13.04 reads [1.41, 24.82]** against that same multiple. Its higher success at 32 matters. At equal success the best fixed mixture still used fewer reads.

The mixture is an optimistic retrospective comparison. At eight we could inspect 30 or 39 paragraphs, drawing 39 with probability 0.6061 independently of the question. On this sample that would match the live success count **in expectation**. The result is a lower envelope over every fixed depth including randomized choices. It is not a new deployed policy selected on untouched data.

## Is a twofold improvement even possible?

Imagine we are given the winning ranks. Pay just the minimum eight inspections on every case we allow to fail. Succeed on the easiest 1,918 questions by inspecting through their last winners. This cannot cost more than any prefix strategy with at least that many successes. Compare this ideal floor with the best fixed mixture at each level.

| Requested | Matched fixed mixture | Best possible mean for a prefix | Maximum gain | Observed gain |
|---|---:|---:|---:|---:|
| 3 | 19.04 | 4.63 | 4.11× | 1.05× |
| 8 | 35.45 | 13.20 | 2.69× | 0.83× |
| 32 | 105.67 | 53.54 | **1.97×** | 0.84× |

At 32 the twofold goal is **impossible on this sample at the observed success, for a prefix in this order**. Even advance knowledge falls short. At eight it would require at most 17.73 opened passages. There is only a 4.52-passage margin above the ideal floor. A better policy needs either much better knowledge of unknown scores or the ability to buy a late passage without buying all those before it.

With the **original model** as the final authority the primary live rule returned all three exact lists on 1,841 questions. At eight it opened 98.67 passages, compared with a 70.50 matched fixed mixture. It found 624 complete sets versus 626 in a full read. That use requires the original document vectors. These are counts from a verified replay. The [live service](../LAST-CLOCK.md) measures actual latency from the raw question.

## What happened on actual requests?

The [service comparison](../LAST-CLOCK.md) started from the raw question string, ran the selected encoder and reader and returned all eight ordered addresses and their exact UTF-8 paragraphs. Each of the 20 methods made independent calls on all 1,953 questions in two opposite orders, for **78,120 timed requests** on one CPU thread. The service uses half-precision original document vectors expanded once in memory. The earlier calibrated reference used single precision. We retained every difference.

**Both adaptive readers saved work against a full scan. Neither beat its fixed-size alternative.** The fastest tested direct control meeting the empirical one-point tolerance on both hits at three and completion at eight used BM25 to select 128 candidates for the original-vector reader. Its 9.64 ms mean includes about 8.76 ms of neural query encoding. To be twice as fast at this quality, the entire service would have to finish in **4.82 ms**. Even zero-cost search could not meet that target with the same measured single-question encoder.

| Operation | Mean ms | 95th percentile ms | Any in 3 | Complete in 8 | Complete count | Four-source count |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.19 | 0.36 | 63.82% | 24.76% | 469 | 1 |
| Full original | 16.85 | 27.88 | 83.14% | 33.37% | 626 | 1 |
| BM25 then 32 original | 9.11 | 9.50 | 79.41% | 30.15% | 564 | 1 |
| **BM25 then 128 original** | **9.64** | **10.12** | **83.19%** | **33.08%** | **618** | **3** |
| BM25 then 512 original | 11.78 | 13.37 | 83.00% | 33.35% | 626 | 1 |
| BM25 then 128 compact | 9.65 | 10.22 | 82.61% | 33.10% | 617 | 2 |
| Three-byte word score | 9.40 | 10.13 | 79.70% | 30.81% | 576 | 0 |
| Full twelve-byte score | 14.20 | 21.20 | 82.46% | 32.79% | 615 | 0 |
| Fixed 34 compact | 9.95 | 11.10 | 82.46% | 32.74% | 614 | 0 |
| Adaptive compact | 10.26 | 11.93 | 82.52% | 32.64% | 612 | 0 |
| Fixed 72 original | 9.90 | 10.65 | 83.20% | 33.27% | 624 | 1 |
| Adaptive original | 10.49 | 12.08 | 83.15% | 33.27% | 624 | 1 |

Means and percentages weight each of 19 works equally. Counts use all 1,953 requests including the two editions of the same work and any missing address mappings. Four-source counts are out of 509. Percentiles use all individual calls. The table shows a selection. The [20 services](../results/last_test_service.csv) include coverage, word counts, stage breakdowns and ranking agreement. The [timing and storage table](../results/last_test_costs.csv) gives pooled totals. The control was identified from point estimates on this panel. That is a demanding retrospective comparison, without a new confidence guarantee of equivalence for the selected control.

## Were the speed and quality goals met together?

The [adjusted intervals](../results/last_test_intervals.csv) use 20,000 paired whole-work resamples with a common adjustment across twelve planned contrasts.

| Adaptive reader | Time ratio against own exhaustive target | Against fixed policy | Against one extra batch | Completion change against own exhaustive target |
|---|---:|---:|---:|---:|
| Twelve bytes | 1.38× [1.24, 1.54] | 0.970× [0.961, 0.977] | 0.997× [0.992, 1.004] | −0.15 points [−0.41, 0.00] |
| Original vectors | 1.61× [1.37, 1.88] | 0.944× [0.931, 0.956] | 0.991× [0.981, 1.000] | −0.10 points [−0.33, 0.00] |

Against the exhaustive **original**, the compact adaptive reader lost 0.73 points of completion, with an adjusted interval from −1.61 to +0.33. This fails the stipulated lower limit of −1. Both adaptive time ratios failed the twofold requirement. The policy with no shift found 627 complete sets with the original vectors. One more complete request than the original remains compatible with a changed set of errors.

**Finite checks.** Every live order, depth and batch count matched an independent serial replay on the newly computed scores. Both timing passes agreed. Comparing to earlier saved rankings, the word, offset and twelve-byte readers had no order or set changes. Neither did the current original reader compared with the earlier **half-precision** array. Only 1,837 of 1,953 original-vector orders matched the earlier full-precision benchmark. The live adaptive original reader changed 113 orders, 24 sets and 365 stopping depths relative to its full-precision calibration replay. The maximum absolute discrepancies were zero for query coordinates and gathered original scores versus their own full scan, $1.12\times10^{-16}$ or less for the word score and $1.53\times10^{-8}$ or less for the compact score. [Checks by edition](../results/last_test_verification.csv)

**Repeated use.** Across all editions, the two compact records for adaptive retrieval occupied 81.17 MB and their ready numerical arrays 457.69 MB. Their shared files added 140.26 MB. The BM25 plus original alternative stored 1,071.14 MB plus 134.32 MB shared. Exact quotation also needs the book text. The [cost projections by edition](../results/last_test_volumes.csv) give each edition 10,000 fresh questions at its measured mix. Across the resulting 200,000 projected calls, writing, loading and reading total 3,703 seconds for adaptive compact, 3,690 for adaptive original and 3,382 for BM25 plus 128 original. A full original scan gives 4,809 seconds. Initial application startup adds about 0.57 to 0.58 seconds per fresh process. Earlier writing measurements ran with other work present. These are projections with a shared fixed model and no new training. There were no 200,000 fresh calls or downstream answer generations in this comparison.
