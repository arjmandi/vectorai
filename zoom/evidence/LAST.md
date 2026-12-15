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
