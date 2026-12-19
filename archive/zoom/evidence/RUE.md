# Can perfect stopping alone buy a twofold saving?

**No, at the observed mean prices.** Across three collections the twofold target leaves 7.43 seconds for full reading if the rest of the queue service is unchanged. At its observed average price this buys 2,450 full reads. The cheap reply leaves enough errors that even a perfect correction on every purchase needs **at least 4,558**. Choosing the best actual passage to read with prior knowledge of the answers still needs **at least 4,843**. A cheaper implementation of a read or a change to the work done on every question can change this comparison.

[Plan](../RUE.md) · [Measured service](QUEUE-LIVE.md) · [Lower-bound proof](../THEORY.md#942-minimum-paid-work-after-a-fixed-first-answer) · [Price calculation](../results/rue_rates.csv)

## First, verify what a free stop would have returned

The queue already paid to locate and propose an answer for each of its 30,000 requests. Use every one, whether or not that proposal was eventually accepted. Recover the exact character addresses of these words and all eight alternative readings from the original services. Check source, request order and hashes. The 8,424 original stops reproduced their delivered addresses. Separate regrading reproduced both services' article scores. The earlier collections are familiar. No new model has been evaluated on them here.

| Outcome | Denominator | Proposal alone | Queue served | Eight served | Eight minus proposal, points and 95% limits |
|---|---:|---:|---:|---:|---:|
| Answer F1 | 30,000 | 69.28 | 84.90 | 85.48 | 16.19 [15.39, 17.03] |
| Right paragraph | 30,000 | 89.65 | 91.44 | 91.17 | 1.52 [1.14, 1.92] |
| F1 on low retrieval | 1,244 | 41.40 | 69.22 | 65.32 | 23.93 [20.92, 26.87] |
| F1 on low locator | 480 | 17.15 | 58.85 | 55.45 | 38.30 [33.85, 42.93] |

These are [10,000 paired article draws](../results/rue_differences.csv) stratified by collection, with [154 articles](../results/rue_articles.csv) in the pool. Verifying one address is different from knowing that it answers the question. In particular, a correct paragraph can still yield a very poor answer. The receipt reconstruction uses the first timed queue repetition. The price comparison retains the published time summary.

## How many expensive corrections are unavoidable?

Give an ideal decision maker all true grades. Let it return the initial proposal or select any one of the recorded eight full answers for one full purchase. There is no charge for guessing the right alternative. As a second, even more generous experiment let the correction always be perfect and cost only as much as the cheapest of the eight passages. That relaxation grants even a missing source. It is an upper limit on possible improvement from any one payment.

Compute the least bill for a fractional improvement in each of four outcomes, then check supporting prices for all four constraints jointly. Round the answer scores in favor of the ideal controller. Take the ceiling of a rational lower bound on the integer workload. The binding individual bound in the pool was overall F1. The costs below are **separately minimized**, so the cheapest call count and cheapest position count may require different choices.

| Correction permitted | Quality relative to eight | Minimum calls required by the bound | Minimum real positions required by the bound |
|---|---|---:|---:|
| Perfect answer, cheapest price | Within one point | 4,558 | 453,984 |
| One of eight recorded answers | Within one point | 4,843 | 782,062 |
| Perfect answer, cheapest price | No loss | 4,858 | 492,256 |
| One of eight recorded answers | No loss | 5,314 | 868,889 |

The actual communication and scheduling constraints would only make ideal routing harder. These are necessary costs for a fixed cheap reply and a declared menu. Achievability is a separate question. A new small reader with different outputs falls outside this bound. [All 32 calculations](../results/rue_bounds.csv) include integral certificate prices and the numerator and denominator behind each rounded result. Unit tests compare 28 random problems with full linear programs and a small case with direct enumeration.

## What prices would work?

At one point of tolerance the selective competitor took 166.803 seconds. The target is 83.401. Queue work outside the full reader took 75.968 seconds. The allowed 7.434 seconds buys 2,450 calls at the measured mean per full call, or 425,682 actual positions at the measured mean per actual position. Even the second, length-sensitive price excludes a change to stopping alone in the pooled comparison. The position price for a perfect correction by itself would *not* rule out the second individual collection.

| Collection | Calls affordable | Calls required from the eight | Positions affordable, approximate | Positions required from the eight |
|---|---:|---:|---:|---:|
| 1 | 756 | 1,579 | 132,867 | 260,459 |
| 2 | 981 | 1,622 | 170,038 | 259,796 |
| 3 | 680 | 1,642 | 117,375 | 262,297 |

Each individual comparison uses its cheapest qualifying direct service. Pooling selects one common competitor and enforces the quality floors on the pool, so it need not give the sum of the three individual results. At the observed mean call price the proposal would need at least **76.31 F1** even with the most favorable possible corrections. Alternatively, at unchanged mean prices for the eight recorded alternatives, the optimistic bound requires saving at least **7.26 seconds elsewhere** when billed per call or **6.22 seconds elsewhere** when billed per position. A feasible reader may need much larger savings. The actual extra time per read depends on batch structure, length, machine and implementation.

With **zero loss** the only qualifying historical comparison was eight reads at 769.875 seconds. The fixed-price calculation does not rule out halving that slower time. The actual queue fails the zero-loss quality condition. At that quality, imposing the faster one-point clock as an additional stress test rules out stopping alone under both mean price assumptions. Keep the two contracts separate.

The useful design target is now a better first answer **and** cheaper shared preparation. The difficulty of the 480 low-locator cases makes a broad cut to all of the first-stage evidence particularly risky.

[Checked predictions](../results/rue_receipts.csv) · [Rules and tests](../tests/test_rue.py) · [Implementation](../src/rue.py) · [Reconstruction](../experiments/rue_read.py)
