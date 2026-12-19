# One read saved work but did not beat the fastest reader

[Plan](../QUEUE-LIVE.md) · [Earlier held predictions](CONDUIT.md) · [Scheduling proof](RELEASE.md) · [Transferred questions](SQUADSHIFTS.md) · [Recount](../experiments/queue_live_report.py)

The complete service took **166.98 seconds** to index three collections and return 30,000 answers. Reading eight candidates for every question took 769.875 seconds, a 4.61× difference. The fastest qualifying competitor needed only 166.80 seconds. Against it the ratio was **0.999×**. The twofold objective failed. The difference between the two fastest qualifying systems was much smaller than the variation between repeats.

**Later clock audit.** The [original timer](../src/queue_live.py) included span validation while assembling replies. The independent recheck against the source string and the purchase trace ran after the timer. The [expanded comparison](../QUEUE-SWAP.md) measures through those checks. These historical figures retain their original scope.

## Testing the answer the reader actually delivered

Ask 10,000 questions per collection. A method has an independent opportunity to read the passages, including the cost of making a proposal and looking at a second or third candidate. Rebuild and reopen the required index once per type and charge the full measured time to every user. Each run starts with raw question strings. The results include verification and formatting of the quotations with their offsets. Shared models were already loaded and warm. The compute device ran one service at a time. Some low-priority, single-thread host preparation for a separate experiment overlapped. There was no competing device trial. The order varied by collection.

| Reader | Mean full reads | All F1 | Right paragraph | Low retrieval F1 | Low locator F1 | Seconds | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| One fixed | 1.000 | 84.08 | 89.71 | 53.60 | 23.23 | 156.43 | No |
| Selective proposal | 1.042 | 84.82 | 91.36 | 70.87 | 58.87 | 166.80 | Yes |
| **Shared queue** | **1.000** | **84.90** | **91.44** | **69.22** | **58.85** | **166.98** | **Yes** |
| Independent decisions | 1.076 | 84.94 | 91.36 | 70.95 | 59.08 | 167.20 | Yes |
| Earlier vote | 1.089 | 84.73 | 91.57 | 70.47 | 56.79 | 168.27 | Yes |
| Guaranteed bound | 1.000 | 84.90 | 91.44 | 69.21 | 58.83 | 171.31 | Yes |
| Remaining lengths | 1.000 | 84.91 | 91.44 | 69.22 | 58.85 | 173.76 | Yes |
| Fixed mixture | 2.218 | 84.37 | 90.04 | 64.03 | 52.97 | 262.50 | No |
| Earlier reader | 1.874 | 85.24 | 90.85 | 67.01 | 55.35 | 264.91 | Yes |
| Eight reads | 8.000 | 85.48 | 91.17 | 65.32 | 55.45 | 769.875 | Reference |

[All four panels including pooled totals](../results/queue_timed_summary.csv) · [Competitor selection](../results/queue_timed_choice.csv) · [Paired uncertainty](../results/queue_timed_intervals.csv) · [Differences from the queue](../results/queue_timed_contrast.csv)

A pass allows a one-point loss relative to eight reads on **each** of the four observed scores. The low groups consist of 1,244 and 480 requests where the annotated paragraph was present but ranked fourth or worse by retrieval or the locator, respectively. They can overlap. The guaranteed bound and remaining-length rules schedule the same policy and do not enter the independent competition. The fixed mixture uses shares optimized on earlier pooled results. Its observed random allocation and numerical predictions differed from those used to set its expected scores. It was never guaranteed to meet the four floors on a new delivery.

The queue's changes from eight reads were −0.573 points [−0.791, −0.355], +0.270 [+0.003, +0.540], +3.893 [+1.481, +6.459] and +3.398 [−0.139, +7.062]. Its F1 gain over always reading one was +0.828 [+0.566, +1.100]. Against the selective proposal it was +0.083 [−0.045, +0.210]. Against independent decisions it was −0.037 [−0.171, +0.094]. These are marginal 95% intervals from 10,000 paired article resamples within collection, keeping the delivered decisions fixed. They do not address retraining or reallocating a new queue. The earlier analysis did the latter separately. We have seen these collections before. The [four new domains](SQUADSHIFTS.md) give a more demanding picture of how quality transfers.

## Each collection is a separate timing test

| Collection | Queue F1 | Worst change, points | Queue, s | Fastest qualifying alternative | Other, s | Ratio |
|---|---:|---:|---:|---|---:|---:|
| 1 | 84.66 | −0.723 | 56.53 | Selective proposal | 56.24 | 0.995× |
| 2 | 84.22 | −0.489 | 55.27 | Independent decisions | 56.18 | 1.016× |
| 3 | 85.83 | −0.508 | 55.17 | Selective proposal | 54.18 | 0.982× |

Every observed panel passed the four floors. On individual panels some lower uncertainty limits crossed a floor. Pooling first and selecting one common comparison yielded the 0.999× result. Comparing the sums of the fastest and slowest repeated totals in opposite directions gave a range from 0.9963× to 1.0016×. This sensitivity range describes repeat timing only. Under the stricter rule that every lower 95% quality endpoint also pass, the pooled comparator was unchanged.

## Why spending fewer reads did not save time

The queue paid for 30,000 full reads plus 30,000 smaller proposals. It assigned zero full reads on 8,424 requests, one on 17,646 and more than one on 3,930. The selective service used 31,256 full reads with only 19,552 proposals. The queue saved 1.72 seconds on full reading and spent 1.95 seconds more on proposals. Across the three collections the more aggressive schedule required 54 rounds of calls and no repairs. The guaranteed bound needed 112 rounds, and the simpler remaining-length rule needed 154.

| Cost of the queue | Seconds |
|---|---:|
| Construct and reopen the index | 21.910 |
| Retrieve candidate passages | 19.121 |
| Locate individual words | 14.262 |
| Compute neighborhood features | 13.663 |
| Projection and prediction | 1.619 |
| Make preliminary proposals | 4.749 |
| Read selected passages | 91.010 |
| Decisions and formatting | 0.643 |

To reach half the time of the selective service, the total must fall to **83.401 seconds**, a cut of **83.576 seconds**. Free proposals would barely move the result. If only full reading changed, everything else would consume 75.968 seconds. The 91.010-second stage would have to take at most 7.434 seconds, requiring **12.24×** at the same quality. Conversely, making every other stage free would leave 91.010 seconds, already over budget. This is a necessary cost condition for a change confined to one stage. A joint change must also hold quality. [All cost limits](../results/queue_timed_limit.csv) · [Calculation](../THEORY.md#740-a-necessary-improvement-for-an-end-to-end-target)

## Did parallel service change the answer?

Ten services and four repeat runs made 420,000 actual deliveries. All 120,000 paired requests on repeat runs reproduced the orders, charges and returned coordinates, with zero changes in the recorded scores of shared reads. The cross-schedule comparison was different. Against the guaranteed schedule, 3,632 of 30,000 common reads had a numerical change and two proposed spans moved. The final choice changed its coordinates twice. Against the remaining-length schedule, 4,892 of 29,999 common reads had a numerical change, five candidate spans moved and four delivered coordinates changed. This does not invalidate the scheduling proof. It makes the fixed-input qualification in the proof operationally important.

Against the previously stored queue, 286 questions received a different number of reads. The final source paragraph changed 36 times and the delivered coordinates changed 57 times. Several input calculations changed together. These counts do not identify a single cause. [Paired actions](../results/queue_timed_paired.csv) · [Article totals](../results/queue_timed_articles.csv) · [Service records for the first collection](../results/queue_timed_part1_services.csv) · [Timing and tests](../REPRODUCE.md#iv-time-the-entire-one-read-queue)
