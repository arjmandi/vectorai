# Can we save time and preserve every answer?

**Knowing all four forthcoming prompts helped against fixed blocks. The difference from ordinary reuse was small.** On eighteen complete reading sessions, planning block boundaries reduced total time to 219.05 seconds. Ordinary prefix reuse took 221.70 seconds. All schedule pairs reproduced the fresh answer, first scores and valid cache entries exactly on these requests.

[Timing plan](../STABLE-LIVE.md) · [Shared prompt proof](../THEORY.md#618-when-can-a-cached-calculation-exactly-reproduce-a-fresh-one) · [Why a boundary can matter](STABLE-TAIL.md) · [Timing rows](../results/stable_live_timing.csv) · [Summary](../results/stable_live_summary.csv) · [Rerun](../REPRODUCE.md#gg-reproduce-the-remaining-difference-and-time-a-fixed-prefill-schedule)

## One machine, four views per session

We drew two sessions from each of nine groups formed by the original wave and prompt style. All four views of each session were supplied to the scheduler. Each of four schedules ran with fresh prefill and again with prompt reuse, with randomized schedule order and alternating cold-first assignment. We used the original pinned Qwen3 4B model, greedy decoding and the same 80-token cap. Every mode generated 1,867 tokens over the 72 requests. No answer was reused to serve the next request.

| Execution | New prompt positions | Prefill calls | To first token, s | Complete, s |
|---|---:|---:|---:|---:|
| Original fresh | 91,159 | 207 | 362.17 | 403.53 |
| Fresh using the planned cuts | 91,159 | 288 | 362.36 | 403.69 |
| Reuse only full 512-token blocks | 61,463 | 149 | 251.55 | 292.68 |
| Ordinary maximum reuse with corrected visibility | 42,313 | 110 | 180.51 | 221.70 |
| **Plan boundaries at multiples of sixteen** | **42,759** | **162** | **177.77** | **219.05** |
| Plan boundaries at arbitrary positions | 42,313 | 162 | 181.87 | 223.05 |

Times sum over all individual calls including scheduling. The first-token column stops at the first response token in each request. End-to-end time includes the remaining generation. The planned method took about 0.018 seconds for the scheduler itself. The test started after model loading and tokenization. It excluded the later equality checks. It was single-stream on an M1 Pro under shared load.

**What matched?** For each method, all 6,720,970,752 key and value entries in the valid prompt states and all 10,939,392 first-score entries matched its own fresh execution. All generated token sequences and texts matched too. Against the ordinary fresh schedule, the recorded comparisons between methods were for token sequences. No change was observed. This does not undo the separate [six-token counterexample](STABLE-TAIL.md). That case was deliberately outside the draw.

## Is this the factor of two we wanted?

For time to first token, planned reuse was 2.038 times as fast as starting over with the same cuts. For the complete answer this fell to **1.843**. It was **1.336** times as fast as fixed 512-token reuse and finished sooner in all eighteen sessions. Against ordinary maximum reuse, the complete ratio was **1.012**, with 14 wins in 18 sessions. The system processed 446 more prompt positions than ordinary reuse. The small timing difference could depend on model calls, launch grouping and device load.

[An exploratory paired analysis](../results/stable_live_pairs.csv) counted all 262,144 ordered ways to redraw two sessions with replacement in each of the nine groups. Each redraw preserves all four views and all schedules for a selected session. The central 95% resampling intervals for complete ratios were [1.803, 1.887] versus fresh with matching cuts, [1.311, 1.363] versus fixed blocks and [1.008, 1.016] versus ordinary reuse. These intervals describe variation among the recorded sessions under those weights. They do not resample another timing of the device, randomize background load or establish performance across new books.

The [online counterpart](STABLE-ONLINE.md) has less advance information and aims to reproduce the original fresh result at all levels. These experiments answer a numerical question about generating the same words. Whether those words improve as more evidence arrives is a [separate comparison](TURN-REVISED.md).
