# Can we reuse a reading without changing it?

**Two decisions changed in 258 prompts with a mathematically correct mask.** Restoring the original order of positions inside attention reproduced every recorded score on the fitting checks. A subsequent change avoided recomputing most of the repeated queries. These are measurements of one causal reader on two fitting questions, with other experiments in progress.

[Shared paths](../PETAL.md) · [Position order](../PETAL-LAYOUT.md) · [One owner per state](../PETAL-OWNER.md) · [Proof](../THEORY.md#939-shared-causal-histories-and-ownership-of-an-update) · [Pilot inputs](../TULIP.md)

## Why the first arithmetic check was inadequate

Use the [Qwen3 reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) with [fixed four-bit weights](https://huggingface.co/mlx-community/Qwen3-Reranker-0.6B-4bit/tree/5f324548f1d20c2b5a450f126fc6ef2fb1126524). Read the difference between the yes and no logits. Each separate scoring input consists of the same question, the beginning of an actual excerpt and the specified response prompt. The reader has no answer key. Tokenize each complete request independently. Shared initial tokens have exactly the same history. Two different requests with identical content still have distinct decision nodes. An explicit dependency check verifies every history and position, including hidden nodes. Changing tokens outside a history left **every protected score unchanged** in [nine initial](../results/tulip_sibling.csv), [nine reordered](../results/tulip_isolated.csv) and [twelve owner](../results/tulip_foreign.csv) interventions. In each intervention a different output moved by at least 26 score units.

That isolation does not settle rounding. Among [48 initial prompts](../results/tulip_pilot.csv) with 7,831 input positions, grouping common prefixes reduced projected positions to 2,765 at a cap of 1,024. The largest change in the final log odds was 0.184, yet no decision changed. A subsequent test included every registered eight-word sample and sentence boundary on the same passages. The square ancestry mask at a cap of 512 [changed two decisions](../results/tulip_layout.csv). Their largest previous lead was just 0.030. The [rotation audit](../results/petal_rotations.csv) also found that the device and arithmetic type mattered. For example, rotating in the native type on CPU reproduced the tested bfloat16 rotations exactly. The float basis used on the GPU still gave three differing bfloat16 components across the two bases. Several arithmetic differences are possible. These results do not isolate one kernel as the cause.

## How to avoid multiplying every query twice

Restore each path's actual key positions and use the native rotation on the complete path. Each token shared across paths has one set of projected vectors. Its update can be assigned to any one of the requests containing it. Choose the first. Each request is then responsible for a terminal section of its token list. Compute only those query rows, padded in two groups. Restore a single output for each token, then do its remaining projections and feedforward update once.

| 258 fitting prompts | Projected positions | Padded attention queries | Query–key pairs per head per layer | Changed decisions | Seconds |
|---|---:|---:|---:|---:|---:|
| Ordinary padded reference | 49,660 | 49,660 | 9.83 M | 0 | 47.32 |
| Shared square mask | 6,827 | 6,827 | 3.37 M | 2 | 7.25 |
| Full paths, expansion cap 1,792 | 9,071 | 53,206 | 11.14 M | 0 | 13.68 |
| Full paths, cap 4,096 | 6,925 | 58,635 | 13.41 M | 0 | 11.30 |
| First owner, cap 4,096 | 6,925 | 10,677 | 2.32 M | 0 | 9.36 |

The last comparison saved 83% of the attention products at the same projection count, with an observed 17% time reduction. It still rotated 57,870 rows and retained all corresponding keys and values. All [nine forward and reversed owner comparisons](../results/tulip_owner.csv) reproduced the two logits from all 28 layers on every prompt. The reference for the 258 prompts was ordinary padding, checked against individual execution separately on the 48-prompt pilot. The times are separate observations under concurrent use. They do not measure writing, retrieval, selection, verification or answer quality.

## What was hidden between readings?

[All 1,628 probes](../results/tulip_agreement.csv) cover 1,612 word increments in sixteen passages. The 258 shared locations gave identical scores when measured separately. We reconstructed the omitted scores by linear interpolation. Variation is the sum of absolute changes. The [exact cancellation identity](../THEORY.md#940-what-a-finite-relevance-grid-does-and-does-not-determine) explains why an increase followed by a decrease disappears at a coarse scale.

| Samples used | Probes | Variation seen | Wrong positive/nonpositive verdicts on hidden words | Opposite slope signs out of 1,612 | Mean absolute error on hidden words |
|---|---:|---:|---:|---:|---:|
| First and last | 32 | 26.2% | 280 / 1,596 | 799 | 2.136 |
| Sentence ends and every 16 words | 163 | 34.7% | 48 / 1,465 | 684 | 0.582 |
| Sentence ends and every eight words | 258 | 42.1% | 43 / 1,370 | 662 | 0.439 |
| Every word | 1,628 | 100% | No hidden words | 0 | — |

The largest estimated slope pointed to the true word of largest increase on **zero of 16** passages using the first maximizing location at any coarse resolution. Allowing all ties, the 16-word version contained that word in ten passages across 174 tied positions, and the eight-word version in nine across 97. Counting all tied positions at the endpoint resolution would trivially succeed on all 16 by nominating every word. At the finer grid the worst interpolation error was still 5.71 log-odds units. The [passage-level data](../results/tulip_resolution.csv) record each discrepancy.

This establishes that finer measurement can reveal information the coarse field lost, even when the sampled scores themselves are exact. A reversal in model relevance can be spurious. The next test asks which changes actually help preserve a complete piece of evidence. The [frozen execution choice](../TULIP-DEVICE.md) requires independent numerical checks on every book. No answer-quality result follows from these fitting prompts.
