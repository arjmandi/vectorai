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
