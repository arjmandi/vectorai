# Making the book reader faster changed its citations

**We passed the comparison against the large model when the books were ready.** A smaller reader with 96 checks took 464 seconds versus 2,291 for the 400M model with 32 checks. The measured difference in complete evidence was +0.36 percentage points, with an interval of −0.60 to +1.33. Including setup reduces the time ratio from **4.93× to 2.96×**. A cheaper version with just eight checks met both quality thresholds on the point estimates against the 400M model. The observed 96-check performance therefore does not establish a saving against the cheapest competitive alternative.

[Plan](../CONTEXT-DEVICE.md) · [Timings and quality](../results/context_live_test.csv) · [Paired uncertainty](../results/context_live_test_diff.csv) · [Static alternative](SWIFT.md) · [Reproducibility study](../CONTEXT-DRIFT.md)

## Serve real requests with the index and reader on the same GPU

Give the reader the title and request a 1,024-word view. Bill every one of the 1,953 requests in 20 books. Score the 1,861 gradeable requests across 19 books, with equal book weights. Complete means every marked source appeared. Partial counts the fraction of marked sources included. The [eligibility note](../CLARIFICATIONS.md) explains the exclusions. Total includes opening the book, building the index, reloading it, preparing tokens when needed and serving the requests. Ready starts after construction. The clock comes from one local run with other work on the machine. The 10,000 paired whole-title draws capture variation by book. They cannot establish precision on another device or another run.

| Reader | Checks | Complete | Partial | Ready, s | Total, s |
|---|---:|---:|---:|---:|---:|
| Initial scores | 0 | 41.15% | 65.34% | 99.87 | 557.68 |
| Adapted scores | 0 | 41.43% | 66.19% | 100.96 | 558.78 |
| Adapted small | 8 | 42.13% | 66.82% | 136.18 | 603.00 |
| Adapted small | 24 | 42.43% | 67.49% | 198.49 | 665.31 |
| Adapted small | 48 | 42.63% | 67.47% | 291.12 | 757.94 |
| Adapted small | 96 | 43.11% | 67.92% | 464.41 | 931.24 |
| Released 32M | 32 | 40.54% | 65.77% | 217.67 | 684.50 |
| Released 400M | 32 | 42.75% | 67.53% | 2,291.21 | 2,758.03 |
| Adaptive half budget | 47.32 | 42.71% | 67.64% | 285.71 | 752.54 |
| Simple adaptive alternative | 23.19 | 42.54% | 67.57% | 194.97 | 661.79 |

The ready ratio against the larger model was 4.93 [4.67, 5.15], and the cold ratio was 2.96 [2.61, 3.33]. At five repetitions of this workload the projected ratio is 4.28 [3.94, 4.58], assuming unchanged requests per pass, no output cache and constant throughput. Partial coverage changed by +0.39 points [−0.31, +1.16]. On 480 four-source requests, complete coverage was only **2.71%** for the 96-check system. The difference there was −0.41 points [−1.97, +1.22]. These are exploratory comparisons on known books.

At its observed ready cost the half-budget method beat the [best mixture](../results/context_live_test_frontier.csv) of fixed approaches by just +0.05 points [−0.41, +0.30] in completion and +0.01 [−0.22, +0.26] in partial coverage. Both mixtures interpolated between 24 and 96. This run supports a smaller trained reader. It leaves the added value of dynamic spending unresolved.

## What changed when we moved the writer?

The writer computes paragraph vectors, vectors of short groups and token-level comparisons. On [14 numerical checks](../results/context_device_gpu.csv) the smallest average cosine was 0.99999905, and the worst individual value 0.99998736. The separate [audit at 96](../results/context_live_test_audit.csv) still found that 1,028 of 1,953 single displays and 1,671 of 1,953 sequences of displays changed at least one source compared to earlier processing. The CPU produced the earlier source representations, with neural reviews already on the GPU. Neither passage list is the answer key.

We repeated every request in five specified books (440 questions), keeping the original groups of 32 or fewer. For the [initial lists](../results/context_drift_sets.csv), count a change separately in membership and in exact order. The [nested result](../results/context_drift_totals.csv) counts a request once if any of its four displays changed membership, regardless of order.

| Writer vs archived inputs | Top 8 sets / orders changed | Top 32 | Top 512 | Changed 1,024-word views after 96 checks | Changed nested requests |
|---|---:|---:|---:|---:|---:|
| Rebuilt CPU | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 0 |
| GPU 16-bit | 27 / 93 | 107 / 426 | 393 / 440 | **216** | **359** |
| GPU 32-bit | 0 / 2 | 2 / 28 | 9 / 435 | **51** | **124** |
| Repeated GPU 16-bit vs itself | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 0 |

**The 32-bit run kept all 440 top-eight sets yet 51 final single views changed.** The review and the final selection can depend on later candidates, on order and on continuous features. At 16 bits, 5,172 of 5,693 previously visible positions survived, 521 disappeared and 532 were added. At 32 bits 5,569 survived, 124 disappeared and 111 were added. The mean per-request Jaccard overlap rose from 84.58% to 96.59%. A high overlap rate and a high incidence of changed citations can coexist.

## Where to intervene

Before reviews, changing just the token-interaction model on both sides altered 197 of 440 displays. Changing only both dense vector models altered 50. Changing just the stored token bank altered 193, while changing just the query token vectors altered 117. The effects overlap. The fully changed half-precision system, still before reviews, changed 197. Repeating a query against the same 16-bit bank changed zero. These swaps reuse observations and carry no timing claim. We did not grade the diagnostic substitutions against labels.

For a reproducible quotation, keep the exact versioned source and chosen intervals along with the compiler and precision settings. Preserve the earlier inputs where fresh recomputation must reproduce the historical run. Increasing intermediate precision repairs many discrepancies. A similarity test on its own cannot protect the answer shown to a reader. A faster implementation has to be judged on the evidence it actually returned.
