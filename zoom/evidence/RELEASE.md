# Can fewer waits preserve the same answer?

**All 43,570 purchases and answers matched with 87 rounds instead of 249.** On five familiar queues the geometric schedule needed no correction. A final check established this from the replies it had actually bought. The reduction in waits was **2.86×**. A separate rule that guarantees the correct purchases before issuing them needed 167 rounds.

[Plan](../RELEASE.md) · [Proof of the bound](../THEORY.md#736-what-can-still-be-spent-on-one-question) · [Final certificate](../THEORY.md#737-certifying-and-correcting-a-speculative-schedule) · [Reader quality](CONDUIT.md) · [Replay](../experiments/release_replay.py)

## What changes

A question has up to eight candidate passages. Only the next one is known. A strong answer can make the rest unnecessary, freeing budget for another question. The original safe scheduler assumed that each higher-priority question could demand every one of its remaining passages. The new bound uses the strongest plausible gain and ignores any harm from changing the current answer. Even this optimistic continuation sometimes runs out of worthwhile purchases early.

The geometric alternative issues the highest-priority 40% of the remaining budget, rounding up. At the end compare the lowest-ranked purchase with the best outstanding offer, including stable ties. If the latter loses, every deeper option must lose too. If it wins, the machine can report a bound on the number of missed purchases, pay for corrections and discard the wrong replies. The correction bill counts both the discarded and the retained work.

| Queue | Requests | Original rounds | Guaranteed bound | Geometric | Extra calls needed by geometric |
|---|---:|---:|---:|---:|---:|
| Original 1 | 10,000 | 50 | 36 | 18 | 0 |
| Original 2 | 10,000 | 52 | 39 | 18 | 0 |
| Original 3 | 10,000 | 52 | 39 | 18 | 0 |
| SQuAD development | 10,570 | 52 | 37 | 18 | 0 |
| AdversarialQA | 3,000 | 43 | 16 | 15 | 0 |
| **Total** | **43,570** | **249** | **167** | **87** | **0** |

The separate audit examined $36\times 43{,}570=1{,}568{,}520$ current and future priorities, counting each suffix after each possible number of purchases. There were no violations. The guarantee depends on the specified bid and monotone cap. The geometric result is a checked observation on each of the five queues.

[Every bound](../results/release_bounds.csv) · [Every round](../results/release_waves.csv) · [Original receipts](../results/conduit_actions.csv)

## How much risk does a faster schedule introduce?

Each row adds the rounds of five independent queues. Missed calls and changed codes compare the first delivery with the original. A code is the returned paragraph rank and choice of paid or proposed words. Different codes could produce the same text. All corrected deliveries matched the original masks, ordered purchases, token bills and codes exactly. They sometimes required more physical calls.

| Schedule | Initial rounds | Missed calls | Changed codes | Rounds including correction | Extra calls |
|---|---:|---:|---:|---:|---:|
| Original | 249 | 0 | 0 | 249 | 0 |
| Guaranteed bound | 167 | 0 | 0 | 167 | 0 |
| One third | 107 | 0 | 0 | 107 | 0 |
| **Two fifths** | **87** | **0** | **0** | **87** | **0** |
| Half | 68 | 85 | 74 | 74 | 87 |
| Two fifths within eight rounds | 40 | 123 | 117 | 57 | 126 |
| Half within eight rounds | 40 | 105 | 88 | 51 | 107 |
| Even pace over eight rounds | 40 | 1,386 | 1,252 | 68 | 1,497 |
| All at once | 5 | 13,146 | 16,379 | 40 | 15,169 |

**A small change in pace broke exactness.** The half schedule passed four queues. On SQuAD development its observed bids proved at least 69 and at most 181 purchases were missing. The actual count was 85. Correction bought 87 more replies. Half within eight rounds had matched the design set exactly. It failed on every larger evaluation queue, including the three 10,000-question samples. There is no basis for treating an eight-round limit as harmless.

[Initial decisions](../results/release_schedule.csv) · [Correction cost](../results/release_repair.csv) · [All totals](../results/release_summary.csv)

## How much of the speed problem did this solve?

The geometric schedule kept all 7,625,402 unpadded input tokens. It reduced calls issued in groups smaller than 32 from 970 to 292. With a batch limit of 32 and widths rounded to multiples of eight, it would require 1,412 model batches instead of 1,519, and 8,030,648 padded tokens instead of 8,427,344. That saves **4.71% of padded tokens**. A large reduction in synchronization can coexist with a small reduction in model work.

The host replay, including the final check, took 0.384 seconds in total versus 0.631 seconds. This single-run timing includes reading paid replies from memory and processing their prices. The device was also running an unrelated book evaluation. It omits indexing, retrieval, proposals, actual neural reads and formatting. Moving the same call to a different device batch can change the numerical reply. A live timing and accuracy comparison is still required.

For a service with an unconditional hard cap and exact agreement, use the guaranteed schedule. Where a few extra calls can be charged, the geometric schedule and explicit certificate offer fewer waits and a check for when the shortcut failed.
