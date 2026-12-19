# Can reuse alone halve the cost of the reading service?

[Question](../SERVICE-TRACE.md) · [Original service](QUEUE-LIVE.md) · [All seven alternatives](LINEAGE.md) · [Direct comparison and joint tests](../results/service_trace_menu.csv) · [Proof](../THEORY.md#1057-when-can-paying-for-the-same-index-only-once-change-the-decision)

**There is a real 1.586× service gain over the earlier direct reader at a one-point allowance. The practical comparison against the cheapest qualifying alternative remains 0.999×.** Merely spreading today's indexing cost across more requests cannot push either to 2× at the measured delivery rates.

## Which service is being compared?

The [original queue](../src/queue_budget.py) uses a learned spatial score and, for proposed answers, a [learned equation on a path](../src/fast_quote.py). The selective system uses some of those same features. The [live program](../experiments/queue_live_run.py) calls two additional controls. One simply reads all eight retrieved candidates. The other, labeled `earlier`, uses the [ordinary convolutional locator](../src/aperture.py), a [fixed initial observation](../output/recovery-live.json) and a [direct ranking](../src/recovery.py) of the predicted value per unit of cost of further reads. Neither uses the field-based proposal or the new spatial features. This identification depends on the code and the saved recipe. The delivery receipts independently confirm zero charges for the projection, neighborhood and proposal stages on those two paths.

All four systems start with shared models warm. The measured price includes writing and reopening a fresh index for every collection and policy, retrieving, inspecting, reading, checking span bounds and formatting. The [original timer](../src/queue_live.py) stopped before a second source-string check and independent purchase verification. The [expanded comparison](../QUEUE-SWAP.md) extends the timer through those checks. No answer is reused. Generic installation and warm-up are outside all prices. This analysis **reuses earlier measurements**. Each pair of systems can differ in many ways, so a change in total time cannot isolate the effect of solving an equation.

| Actual workload | Queue | Earlier direct | Ratio against direct | Cheapest qualifying policy among seven | Ratio against that service |
|---|---:|---:|---:|---:|---:|
| Collection 1, 10,000 | 56.53 s | 88.67 s | 1.568× | 56.24 s | 0.995× |
| Collection 2, 10,000 | 55.27 s | 87.99 s | 1.592× | 56.18 s | 1.016× |
| Collection 3, 10,000 | 55.17 s | 88.25 s | 1.600× | 54.18 s | 0.982× |
| Pooled, one policy for all three | 166.98 s | 264.91 s | **1.586×** | **166.80 s** | **0.999×** |

[Clocks and stage totals](../results/service_trace_clocks.csv) · [Quality floors](../results/service_trace_menu.csv)

The table permits a loss of one point in both F1 and correct source relative to eight reads. The strongest rival on collection 2 was the independent decision rule. The other two and the pooled result chose the selective rule. The pooled price uses one common method across the collections. This is why its value can exceed the sum of individual minimum prices. The separate guaranteed and length-based schedules of the same queue took 171.31 and 173.76 seconds. All three are kept outside the independent alternatives.

**Strict quality failed on each collection.** Relative to eight reads the pooled queue lost 0.573 F1 points and gained 0.270 source points. Even though the eight-read system took 769.875 seconds, this disqualifies the queue under strict parity. Against the closer earlier direct service, the pooled differences were **−0.337 F1 points** [−0.562, −0.106] and **+0.593 source points** [+0.333, +0.860]. Correctly locating the source and giving a good answer are different outcomes. [All paired differences](../results/service_trace_deltas.csv)

## Would more use change the decision?

| Seconds pooled | Write and reopen | Full reading | Other delivery work | Total |
|---|---:|---:|---:|---:|
| Queue | 21.910 | 91.010 | 54.058 | 166.978 |
| Earlier direct | 20.504 | 207.704 | 36.697 | 264.905 |

There were 30,000 full calls and 30,000 small proposals in the queue, against 56,225 full calls in the earlier service. Full reading saved 116.69 seconds. The extra setup and other work consumed 18.77 seconds of that saving. At the measured volume the queue would have to save **another 34.53 seconds** to double speed against this one direct rival. Holding its other costs fixed leaves 56.48 seconds for the full reading stage, versus 7.43 seconds against the cheapest shared alternative.

Now keep quality and delivery time per 10,000 requests fixed. Process $m$ fresh blocks per collection after one write. The direct rival's price divided by the queue's is approximately

$$
\frac{20.504 + 244.401m}{21.910 + 145.068m}.
$$

It rises toward **1.6847×**. No number of repetitions reaches two. Even combining the most favorable observed service times limits the ratio to 1.686×. Giving the queue its index free and charging the direct rival the full write gives only 1.826× at the observed workload. This last calculation is deliberately favorable and is excluded from the measured score. For the individual collections the delivery ratios are 1.665×, 1.690× and 1.699×. A faster eligible rival can only make these targets harder. A change in costs or quality could change the decision.

## How stable is the decision?

These are 10,000 paired article resamples within collection. Retain all delivered questions for each sampled article. In every draw choose the cheapest qualifying alternative again. Recorded clocks and replies stay fixed. The analysis tests sensitivity to the quality sample. It cannot estimate independent timing variation or how a changed queue would reassign requests.

* Under the primary two one-point limits, the pooled queue qualified in 9,999 draws. The earlier direct rival qualified in all 10,000. **Zero draws** reached both quality and 2× against the direct menu or the whole menu. Zero met both requirements on all three collections simultaneously. The same joint decisions failed at strict parity.
* If two extra limits on difficult questions are imposed on both sides, the earlier direct service fails the observed hard-case rule on collections 1 and 2. That leaves only eight reads in the restricted direct menu there. The pooled direct service still qualifies. The stronger quality requirement can increase the apparent speed gain by removing a competitor. Under these four one-point limits the pooled joint counts are 1,758 of 10,000 against the restricted menu and 4 of 10,000 against all seven rivals. Requiring simultaneous success in every collection reduces those to 7 and 0. [Joint results](../results/service_trace_joint.csv)
* All 272 shared entries in the earlier [service analysis](../results/lineage_service.csv) agree. [Code](../experiments/service_trace.py) and [boundary tests](../tests/test_service_trace.py) use the original receipts and reconstruct the stage totals shown here.

**Decision.** Count the saving over the earlier direct policy as evidence about a complete local reading system. Leave the 2× application goal open. For this system the bottleneck is the cost of delivering each block of answers. More reuse alone cannot solve it.
