# Can we make each joint read cheaper?

[Design](../BIRCH-LIVE.md) · [Reader selection](../results/birch_live_board.csv) · [Service results](../results/birch_live_summary.csv) · [Measured comparisons](../results/birch_live_comparisons.csv) · [Costs](../results/birch_live_components.csv) · [Reproduce](../REPRODUCE.md#jn-measure-the-smaller-networks-in-a-prepared-service)

**The eight-layer model shortened a matched service from 31.35 to 23.69 seconds, giving up 84 complete quotations.** The previous 12-layer reader, allowed to decide twice which regions to read, found 62 more complete quotations than the smaller model in 4.84 fewer seconds. None of the twelve smaller models reached the required quality on any of the timed schedules.

## Matched work and the best alternative

We timed 60 services on the same 60 prepared books. Each service received 1,800 questions and delivered 5,400 excerpts. It had to encode the questions, select locations, request actual neural observations, find phrases and return the words. A hit means an entire supporting quotation appears in the excerpt. The original target was 2,682 hits, 54 below the two exhaustive reference readers. We kept each control at its own operating point as well as running a comparison with identical purchases.

| Model and policy | Joint reads | 48 words | 112 | 224 | Hits | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Eight layers, endpoint target | 9,040 | 612 | 908 | 1,091 | 2,611 | 23.32 |
| **Eight layers, change target** | **9,040** | **627** | **918** | **1,106** | **2,651** | **23.69** |
| Twelve layers, matched | 9,040 | 670 | 944 | 1,121 | 2,735 | 31.35 |
| Twelve, decide after each | 4,367 | 665 | 944 | 1,108 | 2,717 | 20.05 |
| Twelve, decide twice | 4,665 | 664 | 943 | 1,106 | 2,713 | 18.85 |
| Twelve, three fixed | 5,400 | 660 | 925 | 1,094 | 2,679 | 20.42 |
| Twelve, four fixed | 7,200 | 662 | 934 | 1,103 | 2,699 | 25.79 |

With the same 9,040 observations, training on the changes corrected 124 mistakes and spoiled 84 compared with endpoint training. That was **+0.74 percentage point [0.00, 1.46]**. The increase of 40 is the same as in the [previous measurement](BIRCH.md). The particular labels changed slightly. Replacing the 12-layer matched model by the eight-layer one repaired 171 misses and spoiled 255 successes, a change of **−1.56 points [−2.69, −0.41]**. Its 1.50× reduction in principal arithmetic yielded 1.324× in elapsed time [1.317, 1.330].

The primary policy was already selected before timing. It missed the quality floor by 31. Compared with the previous two-round reader, it repaired 170 misses, spoiled 232 successes and cost 1.26 times as long. On the two-round reader, encoding and neural issuance together took 16.09 seconds of the 18.85. Only 2.76 seconds remained for other work. Even eliminating the latter entirely would not halve the time of the four-read control.

## The fitted scoring rule changes the comparison

The two earlier adaptive policies use the original scoring models. The fixed policies here use the refitted ones that went with the smaller-model study. Three fixed reads cost 20.42 seconds but fell three hits below the target. Four took 25.79 seconds and passed. Relative to four, the two-round reader was 1.37× faster [1.32, 1.42] with 14 extra successes. The estimate changes to [0.77, 2.25] on reselecting the fastest eligible fixed service in every book resample. In 201 of 10,000 resamples no fixed alternative met the floor. [Threshold tests](../results/birch_live_limits.csv) · [Frequency of each winner](../results/birch_live_winners.csv)

It would be misleading to claim that the gain of adaptation rose from 1.09× to 1.37×. The [previous trial](SPRUCE-LIVE.md) had three fixed reads with the **original** scoring models, reaching 2,684 hits in 20.33 seconds. Its two-round service reached the same 2,713 hits as here in 18.70 seconds. The earlier comparison in the same trial remains the relevant one for that pairing. The [crossed experiment](BIRCH-CROSS.md) showed why reusing a model name does not guarantee the same decision close to the floor.

We also allowed a [random mixture of fixed services](../results/birch_live_mixtures.csv). At the 18.85-second budget, the best expected mixture reached 2,668.35 versus 2,713 for two rounds. This was an advantage of +0.83 point [0.25, 1.31]. Reaching 2,682 in expectation by mixing three and four reads cost 21.23 seconds, a ratio of only 1.13×. Those comparisons concern expected costs under random allocation. They exclude the overhead of deploying several distinct models. None of these comparisons demonstrates a reliable twofold advantage.

## What was measured

Every service occupied every ordinal slot once. The [delivery receipts](../BIRCH-LIVE-DELIVERIES.sha256) account for 655,160 joint reads and 102,408,024 unpadded input tokens. We verified all 324,000 returned excerpts, including their nesting and content hashes. For the adaptive services we checked 1,036,800 region choices in a separate full calculation using the purchased observations. Across the 60 services, [reconstructing replies live](../results/birch_live_origin.csv) instead of using the earlier stored replies moved 144 excerpts, correcting twelve misses and spoiling three successes.

All models were resident. Loading the prepared books took another 8.41 seconds in total. The independent checks took 193.24 seconds. Model initialization, warm-up, book construction and those checks are excluded from request times. [Per-book logs](../results/birch_live_books.csv) · [Device setup](../results/birch_live_device.csv) · [Paid work](../results/birch_live_times.csv) · [Audits](../results/birch_live_checks.csv). The intervals resample complete books together 10,000 times and condition on the measurements. The books have been used for earlier experiments. This is a timed comparison on a familiar workload.
