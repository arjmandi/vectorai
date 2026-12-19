# Four times faster around the neural models

[Design](../SPRUCE.md) · [Schedule](../SPRUCE-LIVE.md) · [Measured times](../results/spruce_host.csv) · [Paired results](../results/spruce_host_comparison.csv) · [Checked inputs](../results/spruce_host_totals.csv) · [Numerical details](../THEORY.md#834-preserve-the-threshold-function-the-reader-actually-sees)

**For the steps outside neural inference, the same answers took 2.57 seconds instead of 10.36.** All 60 books improved. Every one of 2,388,696 checked raw predictions and all 5,400 delivered excerpts agreed exactly. This test replays the saved responses for 1,800 queries with the two-round one-pass Bekko reader. The time to run the encoders themselves is outside this comparison.

## What we measured

The code computes the full search, scores, adaptive purchases, local evidence distributions, nested optimization and text delivery. Each calculation starts anew. Alternate the order of the two implementations within a book and across books. Take the median of three full runs per implementation per book, carrying that run’s components with it. Sum these times over the 60 books. Intervals use 10,000 paired book resamples. Arithmetic means gave a similar overall result, 4.033×.

| Host operation | Previous, s | New, s | Ratio | 95% interval |
|---|---:|---:|---:|---:|
| Term search, field and ranking | 4.139 | 0.967 | 4.28× | 4.16 to 4.39 |
| Region scores | 0.293 | 0.107 | 2.74× | 2.71 to 2.76 |
| Decide which replies to buy | 0.020 | 0.020 | 1.01× | 1.00 to 1.02 |
| Phrase scoring and nested views | 5.880 | 1.450 | 4.05× | 3.99 to 4.12 |
| Format exact text | 0.020 | 0.020 | 1.01× | 1.00 to 1.02 |
| **Total, including fetching saved responses** | **10.358** | **2.570** | **4.03×** | **3.95 to 4.12** |

One-time conversion of the six loaded ensembles took 0.070 seconds on this machine with the native modules already built. The [original load, test and warm-up](../results/spruce_host_start.csv) are separate. The 360 measured calls include 30 questions apiece. The counts in the first paragraph refer to one checked path through the 60 books. In this replay it buys 4,666 regions and uses 726,403 joint tokens. A [fresh neural service](POOL-LIVE.md) made one fewer purchase because its network saw different batches.

## What changed in the code?

- A [compiled forest](../native/spruce.cpp) shares threshold comparisons over a block of 64 rows. A byte holds the chosen leaf identifier. The compiler walks up each tree from children to parent. It sums the original double-precision leaf values in their stored order. Earlier work such as [V-QuickScorer](https://pages.di.unipi.it/rossano/assets/pdf/papers/SIGIR16A.pdf) already exploits vectorization across documents. Our comparison is to the existing LightGBM 4.7.0 prediction path on one numerical thread.
- [Ordered postings and ranks](../native/spruce_rank.cpp) preserve repeated lexical matches, treat signed zeros as ties, cast tied ranks to the original precision and retain the same order within a tie. The prior arithmetic and analytic distance field stay in place.
- [Local occurrence counts](../src/spruce_clauses.py) use one integer cumulative sum per term over the relevant range. The difference at the two ends of any proposed phrase recovers the exact number of matches. The same 34 or 46 features are supplied.

## Two numerical traps and a bookkeeping correction

Four of the first 6,423 synthetic probes exposed a subtlety in the [LightGBM dense converter](https://github.com/microsoft/LightGBM/blob/v4.7.0/src/c_api.cpp#L1291). Tiny values are treated as zero. We folded that rule into every comparison. The revised six predictors passed [6,459 probes](../results/spruce_host_tests.csv). A separate discrepancy came from silently changing the dtype of a mean rank before taking a reciprocal. Restoring the original precision avoids changing later ties. Both happened before the evaluation replay.

The [audit](../results/spruce_host_audit.csv) compared 3,071,880 initial entries, 93,169,478 values supplied to models, all raw scores, the paid and expanded region histories, forecast scores, integer objectives, and exact excerpt bytes. The first reporting script expected 1,260 fixed ranking entries per question. There are 40 arrays of 32 and 20 passage indices, or 1,300, plus the full passage scores. We corrected that dimensional check and verified the original records again.

This is an implementation improvement available to **both** adaptive and fixed readers. The [ceiling on a serial service](../THEORY.md#836-when-can-optimizing-the-host-alone-double-service-speed) depends on the work still spent running the neural encoders. A full delivery test is necessary.
