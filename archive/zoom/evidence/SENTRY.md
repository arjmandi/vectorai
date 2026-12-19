# Can we protect answers without rearranging the queue?

**Yes, with a large remaining cost.** With a private random check before some early answers, we can bound the number of discrepancies on a stream of any difficulty. On the four primary collections the policy used **4.72 of eight reads** in expectation. A fixed threshold used 4.86. An earlier method allowed to survey the queue first needed 4.25. We have yet to halve the work on this panel.

[Question](../SENTRY.md) · [Plan](../SENTRY-STREAM.md) · [Proofs](../THEORY.md#596-a-finite-error-limit-for-decisions-made-in-arrival-order) · [Comparison](../results/sentry_stream.csv) · [Integer certificates](../results/sentry_rates.csv) · [Execution checks](../results/sentry_check.csv)

## The reader's decision

A cheap calculation ranks eight passages. After each purchased reply, another model estimates how much the remaining passages could change the winner. The system can propose the best answer seen so far. Before releasing an offer it sometimes pays to inspect all remaining passages. A verified discrepancy is corrected immediately. It also brings the service one step closer to disabling all early exits for the remaining requests. Each check therefore has both a present cost and a future consequence.

The guarantee concerns agreement with the exhaustive reader. For a known count $N$ of incoming requests the probability that more than $\lfloor N/100\rfloor$ users receive a different address is at most 5%. The requests may be dependent or even chosen in response to earlier mistakes. The proposal and what the full reader would say must be fixed before the latest private coin. Missing that distinction would let a source hide every change whenever a check was due.

Consider the simplest rule. After seeing the first discrepancy in a check, never stop early again. If each proposal is checked with probability $p$, releasing sixteen wrong proposals requires the first sixteen errors all to escape. On a stream of 1,552 requests a check rate of about 17.08% makes that event at most 5% likely. Correct proposals between those mistakes do not affect the calculation. The [general proof](../THEORY.md#597-certify-the-checking-rates-using-integers) allows several discoveries and different checking rates after each. It takes integer operations to verify a rate schedule. For a workload of 16,979, for example, permitting eight discoveries requires checking about 7.30% of offers at a constant rate.

## Where the equation helps

The writer measured 9,861 development trajectories. For each confidence threshold it estimated the chance of a wrong offer and the work saved if nobody checked. The learned signal yielded **68,997 thresholds**, of which 3,261 were undominated and only 58 were needed for the optimal adaptive decision. Each point can represent many very different questions.

Let $V_j$ be the value of the remaining opportunities after $j$ caught mistakes. The equation for a unit-rate Poisson stream with time $t$ remaining is

$$
 V'_j(t)=\max_a\{(1-p_j)s_a-p_j e_a(V_j(t)-V_{j+1}(t))\}.
$$

Here an action is a confidence threshold, $s_a$ its expected saving before verification, $e_a$ its error probability per request, and $p_j$ the check probability. The derivative gives the additional value of one more unit of time. The expression in parentheses at the right tells the reader how expensive it could be to catch a mistake **now**. When the stream is nearly over there are few future benefits to protect.

The unit Euler step gives the exact optimum for a known number of requests under the training model. A finer mesh solves a different arrival model more accurately. Both are forecasts. The proof of limited disagreement holds for either action. The planning inputs here use earlier NewsQA, NaturalQuestionsShort and TextbookQA data with each collection held out for its forecast. The selected thresholds receive the length of a target stream and no responses from it. This is a new comparison on familiar [workloads](WITNESS.md).

## Results in arrival order

Each entry is the expected number of passage reads per question, using the original immutable replies. We compute the mean over the random checks using [probability propagation](../THEORY.md#600-measure-cost-on-an-arbitrary-fixed-stream-without-simulating-the-mean). Each online method can condition on the number of previously detected discrepancies. Fixed keeps the same confidence threshold. Simple uses an earlier gap formula in place of the trained signal. Depth uses the number of reads as its only stopping signal. Survey can pay for its random sample first.

| Stream | Requests | Adaptive | Fixed | Simple | Depth | Survey | Misses in seeded run / allowed |
|---|---:|---:|---:|---:|---:|---:|---:|
| DROP | 1,260 | 5.78 | 5.84 | 6.08 | 7.84 | 5.41 | 2 / 12 |
| DuoRC | 1,499 | 5.71 | 5.80 | 5.95 | 7.81 | 5.26 | 3 / 14 |
| RACE | 646 | 6.05 | 6.16 | 6.21 | 7.78 | 5.64 | 0 / 6 |
| RelationExtraction | 2,122 | 2.99 | 3.21 | 3.72 | 6.98 | 2.44 | 5 / 21 |
| **First four** | **5,527** | **4.72** | **4.86** | **5.15** | **7.49** | **4.25** | **10 / 53** |
| TriviaQA-web | 7,785 | 5.00 | 5.24 | 5.76 | 7.36 | 4.99 | 34 / 77 |
| SearchQA | 16,979 | 5.27 | 6.10 | 6.14 | 6.94 | 5.48 | 60 / 169 |
| **All six transfer sets** | **30,291** | **5.10** | **5.66** | **5.86** | **7.15** | **5.13** | **104 / 299** |
| SQuAD control | 10,570 | 2.81 | 2.98 | 3.13 | 6.74 | 2.55 | 39 / 105 |
| AdversarialQA control | 3,000 | 5.86 | 6.04 | 6.18 | 7.73 | 5.59 | 12 / 30 |

Totals weight requests equally. Allowances in bold are sums of the separate caps. The theorem is per stream and policy. It does not give simultaneous 95% confidence for the table. The realized columns can differ from the expected costs. The individual expected breach probabilities for the main search were at most 3.82%. The seeded run exceeded the cap twice across the additional variants. Holding the threshold for 128 requests on RACE delivered seven mistakes with six allowed. A single-discovery depth rule on SearchQA delivered 173 with 169 allowed. Both failures are included.

The main adaptive plan used a [fixed rate throughout](../results/sentry_rates.csv) on both larger transfer sets. Independently optimizing only among constant-rate plans gave 4.70 reads on the first four, a little better than the main plan. Increasing the rate after detected mistakes offers no general lead here.

## What we learned about scale and reliability

- **Work.** On the first four sets, reads fell by 41.0% and mean reader tokens from 1,462 to 995. Across all six the fitted model predicted 4.68 reads and needed 5.10. On DROP, the chance of exhausting the opportunity for early exits was 83.8%. An underpriced mistake can be expensive.
- **Hard requests.** On the six sets, mean answer F1 was 47.05 versus 47.01 for the exhaustive reader and marked-source success was 80.38% versus 80.18%. Overall expected disagreement was 0.47%. Of 1,576 requests for which the winning passage came after the first four inspections, **5.85%** disagreed. With the fixed threshold this was 2.03%. A different subgroup of 431 had a marked source only among the last four in the original retrieval. Its mean F1 fell from 30.35 to 30.18. Neither definition is available at the time of a cheap decision.
- **Resolution.** Across all eight streams, dividing each numerical step into eight changed only 21 proposed exit depths across all request and counter states, including states never reached. Expected work shifted from 4.59982 to 4.59973. Reusing the same thresholds for 128 requests changed 5,894 such decisions and raised expected work to 4.65972. A finer mesh supplies no new evidence.
- **What can be promised.** Protecting a hidden singleton against any possible set of scores would force a prefix reader to buy at least 7.65 of eight replies even in an easy stream. [The counterexample](../THEORY.md#602-a-hidden-late-mistake-can-cost-almost-a-full-read) assumes that nothing in the representation excludes a late winner. A representation that certifies the missing score cannot win, or directly reveals the late evidence, could change that conclusion.

These measurements count paid replies on an existing data set. A separate execution check withheld unpurchased scores and reproduced charges and decisions for the seeded primary policies. Token and call savings exclude the cost of the new controller, neural execution time, retrieval and preparation of the original observations. No end-to-end speed claim follows.
