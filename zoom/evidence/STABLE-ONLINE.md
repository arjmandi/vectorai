# Can we reuse the previous view without knowing the next one?

**In the accounting model we needed the minimum number of prompt tokens on every one of the 684 sessions.** This uses an extra assumption about the behavior of long model calls. The new policy requires no future prompt. It needs the previous prompt, its stored states, and the text the reader has just requested.

[Plan](../STABLE-ONLINE.md) · [Conditional proof](../THEORY.md#628-reuse-up-to-the-last-change-of-arithmetic) · [Numerical motivation](STABLE.md#what-changed-the-one-remaining-answer) · [Bills at ten thresholds](../results/stable_online_cost.csv) · [Which final calls changed class?](../results/stable_online_risk.csv)

## An instruction the reader can follow

Suppose an original fresh computation splits a prompt of 1,542 tokens into three blocks of 512 and a last block of six. The short block may use different arithmetic. Once 780 prompt states have already been computed, the usual approach would divide the remaining 762 positions into 512 and 250. Our rule asks for 512, 244 and six instead. This preserves the final block even while reusing more than a complete first block.

The policy can change the boundaries of long calls. It keeps short final calls intact. It reuses only positions that belong to long calls in both prompts, subject to the condition that any newly processed long part must have at least ten tokens. The [proof](../THEORY.md#629-the-cheapest-schedule-when-only-the-short-tail-must-be-preserved) shows this minimizes the number of new prompt positions and the number of calls in that class. Compared with unrestricted reuse, at most eighteen additional positions per request are needed in the worst case after the initial prompt. This bound is independent of book length.

## What did the 2,736 prompts cost?

We replayed the same token IDs, pricing each block call at 64 positions and each processed token at one. The numerical references differ. Uniform and online aim to reproduce the original run made from scratch. The earlier aligned schedule has its own fresh result. The unrestricted price is a lower bound with no equality requirement.

| Schedule | Prompt positions | Block calls | Charged total |
|---|---:|---:|---:|
| Uniform 512 reuse | 2,313,373 | 5,624 | 2,673,309 |
| Plan all four views together on a grid of 16 | 1,612,637 | 6,156 | 2,006,621 |
| **Protect the last short block on arrival** | **1,597,400** | **4,189** | **1,865,496** |
| Unrestricted | 1,597,400 | 4,150 | 1,863,000 |

The new bill is **0.134% above the lower bound**, including all its additional calls. It matches that bound on 645 of 684 sessions. All permitted-key pair counts also match, at 1,756,512,605. On this panel, no shared prefix needed to be shortened to protect a terminal block or to ensure the minimum number of new positions. The larger minimum of 32 required four extra tokens. At 256 the extra count grew to 26,411.

For the ordinary maximum-reuse method, 39 of 2,736 requests ended in a different arithmetic class from their original fresh run. The same 39 had a different class somewhere in their active part. None shared a prior position in a different class. A change of class indicates a potential difference. A match does not prove equality.

With a minimum of ten, the new rule has 55 short final blocks. An uncorrected visibility shortcut would expose 8,368 positions to later words across 142 requests under the formula for the pinned GPU. The actual reader explicitly supplies a mask for these shapes. No inference speed or equivalence claim follows until running the reader. A short-block rule alone is insufficient if changes within the long blocks also matter.

## What happened on the device?

The [randomized timing run](../results/stable_online_timing.csv) compared the same 18 sessions as the [earlier timing test](STABLE-LIVE.md). Each method ran in order on all four views, seeing only the current and previous request. Each response used the original pinned Qwen3 4B model, greedy decoding and the same 80-token cap. Timings include the schedule and generation from token IDs. Preparation of the model, tokenization and equality checks were outside the price. Each method generated 1,867 tokens over 72 requests.

| Run | Positions | Calls | First tokens, s | Complete answers, s | Complete ratio to online |
|---|---:|---:|---:|---:|---:|
| Original fresh | 91,159 | 207 | 365.59 | 406.89 | 1.814 |
| Uniform reuse | 61,463 | 149 | 254.46 | 295.75 | 1.319 |
| Ordinary corrected reuse | 42,313 | 110 | 183.04 | 224.15 | 0.999 |
| **Protect short blocks online** | **42,313** | **110** | **183.12** | **224.28** | **1** |

All three reuse methods matched fresh prefill on every checked key and value (6,720,970,752 entries), first-token score (10,939,392 entries), generated token and decoded answer. See [summary](../results/stable_online_summary.csv) and [session hashes](../results/stable_online_sessions.csv). This is an equality test against the original fresh schedule.

The [paired intervals](../results/stable_online_pairs.csv) for the complete time ratios were [1.776, 1.856], [1.296, 1.343] and [0.9982, 1.0007] respectively, using [all 262,144 ordered stratified redraws](../REPRODUCE.md#gw-enumerate-the-paired-session-resamples). Online won 18, 18 and 8 times out of 18. The first-token ratio against fresh was 1.996. These are exploratory intervals for this set of sessions under one realization of device load.

**Did the new rule actually have to act?** No. Compute the last fresh call as $1+((n-1)\bmod512)$ with $n$ from the `positions` column. Its smallest size was eleven. The corresponding minimum for the new work under ordinary reuse, using `tokens`, was twenty. Thus every block here was long enough and the online rule used the same boundaries as ordinary reuse. This run measures the added check on everyday prompts. The separate [six-token example](STABLE-TAIL.md) is evidence that the short case matters. We need to test the rule on all 39 changes of class before judging it there.
