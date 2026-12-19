# Can we reuse a short ending without changing the answer?

**Yes on all 39 selected sessions.** Ordinary reuse changed the first scores on every one of the 39 affected prompts and changed 10 answers. Keeping the last short block intact reproduced the fresh run on every recorded entry of all 156 requests. It took 491 seconds, close to the ordinary reader's 494 seconds. The extra protection produced a reproducibility gain. The timing difference between those two services is inconclusive.

[Selection before testing](../STABLE-RISK.md) · [Earlier 72 requests](STABLE-ONLINE.md) · [Mechanism](STABLE-TAIL.md) · [Conditional proof](../THEORY.md#628-reuse-up-to-the-last-change-of-arithmetic) · [Public replay](../experiments/stable_risk_replay.py)

## What was unusual about these sessions?

A fresh computation divides a prompt into blocks of 512 tokens, with a final remainder. On the local quantized model some computations for fewer than ten rows of input use different arithmetic. Reusing an earlier result usually changes where the next set of blocks starts. As one example, the last six rows of a 1,542-token prompt can instead be processed as part of a 250-row block. The correction restores the six-row computation while reusing the long part of the prefix.

Before executing the model, we identified every case where ordinary reuse would change at least one position's computation class. Of 684 four-view sessions there were 39, each with a single affected request. We ran **all four views in order**. All 39 affected prompts had one through nine tokens in the original final block and ten or more in the ordinary reuse calculation. The preceding 72-request timing test had none. The known six-token case accounts for one of the 39, leaving 38 additional cases. The prompt styles each contributed 13 sessions.

| Ordinary reuse compared with fresh | Requests | Different valid key entries | Different value entries | Different first scores | Changed text |
|---|---:|---:|---:|---:|---:|
| Known example | 1 | 194,531 | 206,304 | 143,974 | 1 |
| Further affected requests | 38 | 5,342,928 | 5,680,489 | 5,397,368 | 9 |
| Other requests in the sessions | 117 | 0 | 0 | 0 | 0 |
| **Total** | **156** | **5,537,459** | **5,886,793** | **5,541,342** | **10** |

In all 39 affected cases the values differed at some positions in the stored state, and the next-token scores differed. In ten cases the generated tokens and the decoded words changed, **25.64% of affected requests**, or 23.68% on the 38 additional cases. This deliberately selected sample cannot establish a typical answer-change rate. We did not grade which of two different responses was more useful. This is separate from the [visibility correction](TRIANGLE.md). Every method here applies the corrected attention mask.

## Does the protection cost extra?

| Service | New positions | Calls | First tokens, s | Complete, s | Changed answers |
|---|---:|---:|---:|---:|---:|
| Fresh computation | 194,246 | 458 | 749.51 | 863.22 | 0 |
| Whole blocks only | 134,342 | 341 | 538.84 | 654.33 | 0 |
| Ordinary reuse | 89,934 | 234 | 378.96 | 494.09 | 10 |
| **Protect the last short block** | **89,934** | **273** | **377.01** | **491.40** | **0** |

The online method needed 39 extra block calls and **no extra prompt positions** compared with ordinary reuse. With both protected and whole-block reuse we saw zero discrepancies on 14,321,369,088 valid key and value entries, 23,702,016 next-token scores, all 5,277 generated tokens and every answer. A real request would need only its own previous and current prompts. The rule has no access to the following prompt.

Relative to protection, complete time was 1.757× [1.724, 1.789] for fresh computation, 1.332× [1.311, 1.353] for whole-block reuse and 1.005× [0.9994, 1.0121] for ordinary reuse. The first-token ratio against fresh was 1.988× [1.969, 2.006]. These descriptive 95% intervals come from 20,000 paired session resamples within prompt style. They reflect this mix of sessions and one realization of the hardware load. Ordinary reuse generated 13 more tokens in total. The wall-clock comparison includes that difference.

We used one Apple M1 Pro GPU, Qwen3 4B, MLX 0.27.1, greedy generation and an 80-token limit per reply. Methods were shuffled within each session and ran from an empty state. Scheduling, model calls and generation are included. Model loading, tokenization and equality checks are outside the clock. Other work was running on the CPU. The observed threshold need not transfer to a different device, kernel, model or precision.

[All counts](../results/stable_risk_counts.csv) · [Timing](../results/stable_risk_summary.csv) · [Uncertainty](../results/stable_risk_pairs.csv) · [Session hashes](../results/stable_risk_sessions.csv) · [Anonymous records](../results/stable_risk_timing.csv) · [Rebuild the comparison](../REPRODUCE.md#ir-replay-the-39-sessions-that-change-class)

The public replay checks the schedules, charged work, aggregate differences and paired intervals from all 624 records. It cannot verify the original tensor entries independently. The [model-side check](../experiments/stable_risk.py) compares them during execution.
