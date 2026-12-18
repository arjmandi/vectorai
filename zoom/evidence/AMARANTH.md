# Can we issue 1,535 sequential purchases in a few rounds?

**Yes for deterministic replies.** The first queue required 15 dispatch rounds and the second 13. In both, the first four rounds handled at least 90% of all calls. All purchased locations, within-question orders, returned answer choices and paid probability estimates agreed with the single-call rule. Each queue still required 1,535 expensive reads. No new service time is inferred from this result.

[Plan](../AMARANTH.md) · [Proof and counterexample](../THEORY.md#998-paying-a-batch-before-the-next-priorities-are-known) · [Adaptive quality at the same allocations](CHERRY.md) · [Implementation](../src/amaranth.py)

## What is safe to do at once?

A request's next priority can go up after a read. We do not know that read's answer yet. Two facts let us schedule work anyway.

* At a fixed queue priority, an eventual follow-up can overtake a rival only if every earlier step needed to reach it could also overtake the rival. The relevant priority is the **minimum so far** for each request.
* A possible future bid is bounded using just the remaining probability mass, the known costs of choices already made, the maximum reward and the fixed decay. For seven possible remaining locations there are at most 128 subsets. We can bound the best intervening priorities for every future depth before observing a new answer.

Rank the visible offers together with these possible future offers. With $R$ calls left, buy only the visible actions in the first $R$ positions. Every such purchase is necessary even if all the unknown offers reach their bounds. Recompute the priorities for the purchased questions and repeat.

## Which bound mattered?

| Upper bound on future priorities | First queue, rounds | Second queue, rounds | First dispatch on second | Calls in second queue's rounds smaller than 16 |
|---|---:|---:|---:|---:|
| Number of remaining choices | 44 | 43 | 192 | 113 |
| Maximum reward and decay | 25 | 24 | 477 | 67 |
| Best reward and smallest remaining mass separately | 16 | 14 | 718 | 21 |
| Compatible subsets, primary | **15** | **13** | **783** | **24** |

On the second queue the actual round sizes were 783, 371, 159, 98, 50, 31, 19, 9, 7, 4, 2, 1 and 1. The mass bound leaves one more round and puts fewer purchases into tiny rounds. The more expensive subset calculation could still lose on a clock.

[First queue summary](../results/amaranth_tune_rounds.csv) · [Second queue summary](../results/amaranth_check_rounds.csv) · [All first rounds and tails](../results/amaranth_tune_waves.csv) · [All second rounds and tails](../results/amaranth_check_waves.csv)

## What was checked?

The original implementation lost earlier priorities after simultaneous dispatch. Two three-slot sequences with positive prefixes (1, 1) and (1, 2) disproved it. We kept the running minimum from the very first offer. The corrected scheduler passed every budget from zero through six for every pair of three-slot streams over 0, 1 and 2, including ties and stopping. We also compared the subset calculation with exhaustive orders of up to seven remaining locations.

A callback returned only purchased replies from a recorded panel. It did not supply the scheduler with a forecast of the next answer. We recomputed each paid posterior on the requested batch. Across four bounds, seven allowances and two queues, all 56 replays and their independent reruns matched the reference. The recorded paths satisfied 349,600 bound checks across the 56 settings, counting repeated paths each time. The 81,520 purchased cells in this accounting include the same questions and repeated purchases across settings. They are **not independent observations**. A diagnostic comparison initially failed to represent an unused signed index in an unsigned array. Casting the archived indices before the comparison fixed that audit.

Live device batches can change outputs. The proof assumes replies are invariant to scheduling. Real timing needs all preparation, compact forecasts, paid calls, copying and verification on the same machine as the strongest direct alternatives. [Reproduce](../REPRODUCE.md#ob-issue-only-certain-purchases)
