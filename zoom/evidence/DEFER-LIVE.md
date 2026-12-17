# Can we show the same number of useful quotations sooner?

[Timing plan](../DEFER-LIVE.md) · [Frozen choices](../DEFER-CHOICE.sha256) · [Predictions before grading](../DEFER-LIVE-DELIVERIES.sha256) · [All 15 readers](../results/defer_live_summary.csv) · [Replay](../REPRODUCE.md#jc-deliver-the-delayed-forecasts-to-a-queue-of-new-questions)

**The fastest qualifying service read in two rounds.** It delivered 2,725 complete supporting phrases across 5,400 views in 27.82 seconds. The fastest qualifying fixed reader found 2,684 in 35.15 seconds. The advantage was 1.26× with the books prepared and 1.002× when we included preparation. We missed the goal of halving the time. The primary method, chosen earlier on validation by how many neural inputs it used, took 29.38 seconds and returned 2,709 hits.

The task was to return the actual text at 48, 112 and 224 words for each of 1,800 questions on 60 books. All three displays for the same question had to keep the words already visible. A hit means that the supporting phrase was complete at that width. The same phrase can earn a hit at all three widths. We did not ask a language model to generate a free-form answer. The previously examined books make this a test of engineering and robustness on this workload.

## Who decides how much to read?

The initial model orders 32 regions. Its estimates stand in for the ones we skip. A neural reader can revise the credit and predict a location more precisely. A separate [exact algorithm](DEFER.md) can defer building the detailed location forecast until it could matter. Every new control also has this option. The two-round rule reads the first candidate, then reads up to seven more whose initial scores are within 1.25 units below the revised, capped first score. The primary rule reconsiders after every reply using a gap of 1.50.

| Service | Neural reads | Batches | Complete phrases | Warm seconds | Qualified |
|---|---:|---:|---:|---:|---|
| Exhaustive bounded score | 57,600 | 2,347 | 2,736 | 221.43 | Yes |
| Previous exact adaptive reader | 10,313 | 1,267 | 2,736 | 55.12 | Yes |
| Decide all at once | 6,354 | 296 | 2,713 | 32.38 | Yes |
| **Two rounds** | **4,718** | **281** | **2,725** | **27.82** | **Yes** |
| Primary, after each reply | 4,483 | 510 | 2,709 | 29.38 | Yes |
| Zero joint reads | 0 | 0 | 2,405 | 11.64 | No |
| Fixed one | 1,800 | 120 | 2,547 | 18.25 | No |
| Fixed two | 3,600 | 180 | 2,621 | 24.27 | No |
| Fixed three | 5,400 | 248 | 2,649 | 29.69 | No |
| Fixed four | 7,200 | 333 | 2,684 | 35.15 | Yes |
| Fixed five | 9,000 | 412 | 2,701 | 40.29 | Yes |
| Fixed six | 10,800 | 478 | 2,713 | 45.63 | Yes |

The [full table](../results/defer_live_summary.csv) also includes the old eight-read prefix and two controls that eagerly expand all phrase forecasts. Eligibility required 2,682 hits and at most one percentage point of loss against the live exhaustive score. Four reads qualified by two hits. Three fell short by 33.

**Why did the method with fewer inputs take longer?** Reconsidering after each reply reduced input from 735,539 tokens to 698,121 but increased the number of neural batches by 229. Joint calls took 16.87 seconds instead of 15.58. With questions offered in groups of 30 per book, the two-round reader was 1.056× as fast [1.044, 1.069] as the primary. Separate requests arriving one by one could give a different result.

## What survived the checks?

1. **Delaying the same computation is safe.** At three reads it reduced 63.37 seconds to 29.69, a 2.13× gain. At six it reduced 79.46 to 45.63, a 1.74× gain. The score, displayed addresses, work purchased and output hashes matched the corresponding eager computations. The [independent checks](../results/defer_live_checks.csv) also recovered the same choices for all three variable policies given their actual observations.
2. **Predicting missing replies changes the result.** Compared with exhaustive reading, two rounds gained the complete phrase in 49 views and lost it in 60. The net difference was −0.20 points [−0.96, +0.52]. The primary gained 45 and lost 72, a difference of −0.50 [−1.17, +0.15]. The lower end for the primary crosses our one-point tolerance.
3. **Live calls can move a quotation.** All services used the same accelerated question encoder. Against the previous [precomputed scores](DEFER.md) two requests changed rank order and no candidate set changed. For the primary, 14 view starts moved on eight other requests and four hits disappeared. In two rounds seven starts moved on five requests and no hits changed. Actual display grades include those effects. See the [comparison with prior observations](../results/defer_live_origin.csv).
4. **The rival matters.** Two rounds were 7.96× as fast as exhaustive reading, 1.98× as fast as previous exact adaptive reading and 1.26× as fast as the quickest qualifying fixed reader. Against fixed four the 86 gains and 45 losses give +0.76 points [+0.11, +1.37]. Selecting the qualifying fixed reader again in each paired resample gives [−0.17, +1.33] for the evidence change and [1.06, 1.64] for the speed ratio. The primary speed ratio was 1.196 [0.997, 1.558].

The [resampling results](../results/defer_live_winners.csv) include 4,946 selections of four reads and 3,734 of five across 10,000 paired book resamples. Neither adaptive rule met both the quality and twofold time criteria in even 0.3% of resamples. We measured each service once per book, with balanced order on a single device. The intervals describe variation across books, without estimating run-to-run hardware variation or correcting for previous design work on these books.

## Where would the next ten seconds come from?

To halve 35.146 seconds we need to reach 17.573. Even the faster two-round service must cut 10.251 seconds. [Measured components](../results/defer_live_components.csv) include 1.68 seconds for question vectors, 4.13 for search, 15.58 for joint calls, 5.94 for resolving the detailed predictions and the remaining time for ranking, decisions and preparing text. Eliminating the 5.94 seconds alone cannot reach the target. An alternative that speeds up common operations must also give the same improvement to the controls.

Opening and building the common search index adds 13.00 seconds to each total, reducing the 1.26× ratio to 1.18×. Charging the previously measured 3,720.75 seconds to embed these books brings the totals to 3,761.57 and 3,768.89. That cost is common and was recorded earlier. Model loading, training, warmup and time waiting for a request group are separate. With a fixed shared setup cost and the measured per-group times, the speed ratio approaches 1.26× from below as use increases. No reuse count alone can bring it to two.

[Paired comparisons](../results/defer_live_comparisons.csv) · [Time still to save](../results/defer_live_limits.csv) · [Per-book requests](../results/defer_live_times.csv) · [Earlier comparison at equal neural input](DEFER-PRICES.md)
