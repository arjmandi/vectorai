# Can we reuse a calculation when the same name appears many times?

**Yes.** On a repeated paragraph of 512 words the time for all 98,432 possible answer strings fell from **4.102 to 0.285 seconds**. On the 1,959-question quotation task, computing just the three requested displays for the large reader took **0.498 instead of 7.836 seconds** on stored scores. All displayed names, order and locations matched. Both numbers measure only the decision step.

[Question](../RELAY.md) · [Plan](../RELAY-CHECK.md) · [Proof](../THEORY.md#584-what-crosses-a-stretch-of-words-without-a-matching-occurrence) · [Full enumeration](../results/relay_dense.csv) · [Three views](../results/relay_select.csv) · [Earlier end-to-end timings](CLERK.md)

## Two different savings

Suppose an answer is mentioned twice. A reader needs the chance that it occurs at least once, conditional on the number of source intervals. Adding the two probabilities can count the same answer twice. The direct computation keeps the first successful instance by excluding earlier matches. Doing this separately for every repeated name can require another pass through most of the text for each one.

1. **Share the work across names.** Store how a stretch of ordinary words changes a partially read answer. Keep an extra channel for starts created inside that stretch. Then jump over words between candidate matches without subtracting nearly equal probabilities. The [proof](../THEORY.md#586-all-distinct-names-in-quadratic-time-including-normalized-overlaps) counts the jumps. With fixed count categories the time is quadratic in the expanded input length, the same order as the maximum number of distinct answers. This is a real-arithmetic operation count.
2. **Ask for less when the price is known.** If the reader has already committed to its weights for each answer count, an upper bound can reject strings that cannot pay for the widest view. The same bound protects both smaller views. It does not preserve the option to change the weights or use the entire table for another prediction. Those requests still need the wider calculation.

## How large did we go?

The first list contains distinct words repeated in the same order. Times in seconds are medians of three trials on one thread. The payload is the returned array size. Temporary working memory is additional. The final two rows use only the fast method.

| Words | Names | Earlier scan steps | Earlier time | Indexed time | Payload, MB |
|---:|---:|---:|---:|---:|---:|
| 64 | 1,552 | 28,336 | 0.0098 | 0.0039 | 0.062 |
| 128 | 6,176 | 222,560 | 0.0703 | 0.0171 | 0.247 |
| 256 | 24,640 | 1,764,032 | 0.5322 | 0.0705 | 0.986 |
| 512 | 98,432 | 14,046,592 | 4.1017 | 0.2847 | 3.937 |
| 1,024 | 393,472 | 112,110,336 by formula | — | 1.0575 | 15.739 |
| 2,048 | 1,573,376 | 895,833,600 by formula | — | 3.9361 | 62.935 |

At 512 words the median gain was 14.41×, with ranges 4.1002–4.1072 and 0.2847–0.2857 seconds. Across comparisons through 512 words the largest absolute probability difference was below $4\times10^{-16}$ and the addresses agreed. The all-equal control is important. Repeating just one word 512 times produces only 512 distinct names. Both algorithms do quadratic work there, with medians of 0.132 and 0.100 seconds. At 2,048 copies the fast calculation took 1.441 seconds. The [data file](../results/relay_dense.csv) includes each repetition of both patterns.

## What happens on real requests?

The scores come from three previously evaluated twelve-layer models on the same MultiSpanQA validation questions. Each number below is a median in seconds for all 1,959 questions, including constructing the partitions and three views. The short range in parentheses gives the fastest and slowest of the three passes. We exclude neural work, preparation of the saved observations, loading, checking and grading.

| How much to keep | Large reader | Protected student | Teacher-weighted student |
|---|---:|---:|---:|
| Earlier screened table | 7.836 (7.810–7.844) | 8.217 (8.214–8.221) | 1.004 (1.003–1.005) |
| Table with stronger bound | 4.187 (4.187–4.190) | 3.789 (3.788–3.790) | 0.646 (0.646–0.648) |
| Table with range index | 1.859 (1.856–1.904) | 1.489 (1.487–1.489) | 0.766 (0.765–0.776) |
| Table with short scans and index | 1.769 (1.762–1.806) | 1.376 (1.376–1.376) | 0.616 (0.616–0.616) |
| Fixed forecast with short scans | 0.498 (0.498–0.499) | 0.498 (0.497–0.499) | 0.491 (0.491–0.493) |
| Fixed forecast with hybrid index | 0.498 (0.498–0.498) | 0.498 (0.497–0.507) | 0.490 (0.490–0.491) |

The protected model benefits most from committing to a single forecast. For the large reader, the bound reduces the number of strings examined in detail from 1,694,992 to 6,798. The extra range index then has almost no effect. If a reader needs the old table, combining short scans and the range index saves a factor of 4.43, 5.97 or 1.63 respectively. An index on its own can lose to a simple bound.

Every comparison covered 5,877 displays per reader and repetition. There were **zero** changes in ordered source addresses. The maximum absolute probability difference over the compared entries was below $3\times10^{-14}$. Keeping this numerical distinction matters near a tie.

## What this tells us about total cost

In the [earlier service](CLERK.md) the large reader spent 8.23 of 36.23 seconds on decisions. Eliminating the entire stage at those times would yield about 1.29×. Both fast and accurate competitors can use the improved routine. A fair end-to-end test must run the neural models again, including every purchase and any table still needed by the router.

## What happened when we ran the full service?

**The improved routine helped the large comparison model more than the leading fast policy.** Against the fastest other reader inside the one-point accuracy screen, the speedup of the signed policy went from 1.23× to **1.18×**. Against the full reader it went from 1.77× to 1.40×. A fast isolated calculation cannot establish a saving for the service.

[Timing rules](../RELAY-SERVICE.md) · [Earlier service](CLERK.md) · [All policies](../results/relay_live_summary.csv) · [Individual clocks](../results/relay_live_time.csv) · [Decisions](../results/relay_live_changes.csv) · [Paired uncertainty](../results/relay_live_effects.csv)

Each of the 18 policies loaded its own models, tokenized its own input, made all its selections and returned three nested views for each of the 1,959 expanded MultiSpanQA validation questions. We repeated this three times per policy with each run in a new process. Questions came with their passages. The time excludes waiting for the four queues and interpreter startup. We use the first pass for accuracy and the median for time. The previous timing comes from a different run. Compare policies within the new one.

| Reader | Central F1 | Earlier seconds | New seconds | New range | Decision stage |
|---|---:|---:|---:|---:|---:|
| Small endpoint | 67.36 | 12.03 | 12.05 | 12.04 to 12.08 | 0.33 |
| Protected small model | 67.22 | 20.35 | 12.47 | 12.44 to 12.68 | 0.73 |
| Discounted gain, 35% | 68.68 | 16.08 | 16.09 | 16.03 to 16.11 | 0.22 |
| **Discounted gain, half** | **70.15** | **20.46** | **20.33** | **20.30 to 20.36** | **0.49** |
| Signed gain, half | 70.45 | 20.50 | 20.45 | 20.36 to 20.45 | 0.52 |
| Discounted gain, 62.5% | 71.38 | 25.20 | 24.09 | 24.08 to 24.11 | 0.84 |
| Discounted gain, 75% | 71.69 | 29.27 | 27.82 | 27.79 to 28.11 | 1.16 |
| Large reader, twelve layers | 71.45 | 36.23 | 28.69 | 28.65 to 28.69 | 0.71 |
| Both on every question | 72.56 | 51.73 | 45.36 | 45.32 to 45.61 | 4.75 |

The faster fixed-forecast calculation can skip many candidates. The second-opinion policy needs a wider candidate table to decide how to combine readers. The large reader alone spent 0.71 seconds on the final decisions instead of 8.23. Its neural work still took 27.48 seconds. The protected student spent 0.73 seconds instead of 8.61. For the signed rule, the same stage changed only from 0.58 to 0.52. Charging complete process time gives 21.05 seconds for signed, 24.70 for the nearest qualifying policy and 29.27 for the full reader.

**Exact output check.** All three repetitions agree with each other and the earlier service on every purchase, answer set and source coordinate. This covers 317,358 display comparisons with the earlier service. Every expansion retained its earlier quotations. In the signed policy, the middle view added 175 names, of which 70 matched, and the wide view added 329 more with 86 matches. A larger display can preserve everything while introducing more errors than correct names. [Expansion counts](../results/relay_live_zoom.csv)

The declared half-budget policy lost 1.296 points [−3.181, +0.552] against the full reader. The simpler signed rule lost 0.999 [−2.843, +0.755]. The intervals resample all 1,941 passage groups together and adjust for 17 comparisons. The 75% policy gained 0.242 [−1.169, +1.664]. Even this does not exclude a loss bigger than one point. Only running both readers on all requests passed that lower-bound test among alternatives to the full reader. No policy passed both requirements.

## How much work must change?

For the signed rule to beat its nearest qualifying competitor by twofold, the median bill must be at most **12.047 seconds** at the new comparison price. The first neural pass plus priority calculation alone took **12.445, 12.386 and 12.468 seconds**. Even making the second read and final decision free while leaving everything else intact would give bills of 13.281, 13.327 and 13.353 seconds. These are subtractions within each run. They hold all other stages fixed and are not estimates of a faster implementation on a different device.

The next useful intervention is to reduce the cost of the first observation or decide which requests need that observation before running it. Any speed claim then has to include the new decision cost, with equivalent opportunities given to the comparison models.
