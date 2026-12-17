# Can we afford to prove which chapter wins?

**The batched reader established every numerical winner and took 1.14 ms for 949 requests.** That is 16.61 times faster than the preceding certified reader in the same trial. The fastest unchecked matrix method still won on time at 0.91 ms and returned the same winner on 947 requests. The engineering goal passed. Beating both competitors did not.

[Plan](../CONE.md) · [Test contract](../CONE-TEST.md) · [Mathematics](../THEORY.md#767-comparing-two-normalized-responses-without-separately-bounding-their-lengths) · [Run it](../REPRODUCE.md#im-verify-a-chapter-at-a-single-setting-in-two-passes)

## The change

A reader describes a scene and sets how much to concentrate on a chapter's most important passages. The full [learned attention calculation](../ORIENT.md) changes continuously with this setting. The previous [adaptive reader](BEND.md) read very few directions but did so one at a time. Here the writer also prepares a short polynomial for each part of the range. It keeps an upper bound on the discrepancy between the approximate and original *directions*. The bound allows their lengths to move together. A single matrix multiplication now gives all the first comparisons. A second, more expensive step is needed only when those intervals overlap at the top.

On 1,312 validation requests, all 15 variations certified every winner. Six directions and four coefficients per direction were fastest. Four directions and six coefficients used the fewest projections. We saved [these two choices](../output/cone-choice.json) for the familiar test panel. No numerical outcomes here represent new unseen books.

| Reader | Projections | Requests refined | Full winner | Certified | Batch ms | First request per book, µs total |
|---|---:|---:|---:|---:|---:|---:|
| Eleven-vector matrix | 556,380 | — | 947 | — | 1.413 | 373.8 |
| Same matrix, compiled finish | 556,380 | — | 947 | — | **0.913** | **98.7** |
| Earlier adaptive reader | 125,729 | — | 949 | 949 | 18.946 | 315.4 |
| Four then eight directions | 223,080 | 576 | 949 | 949 | 3.577 | 116.7 |
| **Six then eight directions** | **304,488** | **62** | **949** | **949** | **1.140** | **107.1** |

All final times are medians of 11 shuffled rounds, one warmup, grouped by the same 15 books, on one host thread with other experiments in progress. The last column charges 15 single requests. Batch times ranged from 1.104 to 1.181 ms for the six-direction reader and from 0.893 to 0.951 ms for the faster matrix calculation. The faster matrix won every round. The new reader met the two cost thresholds in every round. Arithmetic is charged from double-precision query vectors and settings through the return of the address and any ambiguity flag. The older reader returns more intermediate results.

Only 62 of 949 decisions needed the second pass. Its 126 surviving chapter comparisons each paid for all eight projections, including those also made at lower precision. The winning method used 54.73% of the eleven-vector count and **2.42 times** as many projections as the previous adaptive reader. Counting vector comparisons alone would favor the slowest method.

## What had to be saved?

The writer keeps eight 384-component basis vectors, eight pieces with eight controls and nine columns, and 25 more numbers for each piece. At four bytes per entry this is **15,392 bytes per chapter** or 7,188,064 bytes for 467 chapters, 8.90% below the earlier ceiling. Compiling from the existing record took 13.52 ms, writing 13.19 ms and reopening 4.03 ms. These are incremental costs. The original source processing and [calculation of the longer record](../results/bend_test_records.csv) still have to be paid for. The first step in this experiment reuses that work.

## Where a numerical answer is risky

| Extra settings | Requests | New proofs | Abstentions | Wrong proofs | Faster matrix agrees |
|---|---:|---:|---:|---:|---:|
| Two random per description | 1,898 | 1,898 | 0 | 0 | 1,895 |
| Midpoints in earlier unresolved regions | 25,366 | 1,458 | 23,908 | 0 | 15,599 |

At those deliberately difficult midpoints the approximate matrix agreed only 61.50% of the time. The previous adaptive method certified 1,540. Rounding the control table to save space gave up 82 of those proofs by count. The new method made no wrong exclusions at either stage, including on the additional settings. The largest observed absolute projection discrepancy was below $8.72\times10^{-7}$. The analysis assumes ordinary single-precision matrix products. Numerical allowances are checked against the original data. There is no machine-verified rounding proof for arbitrary hardware.

**Which chapter did the reader actually mean?** All the numerical work preserves the answers to one particular equation. That equation chose the intended chapter 379 times out of 949, or 45.18% when weighting chapters and books equally. The unchecked matrix chose it 380 times. A [lexical index](PORTABLE.md) without a variable attention control found it 822 times on the same long descriptions. Encoding the 949 descriptions for the equation took 49.79 seconds. The useful engineering result is a short delay for changing that control on an existing description. It gives little reason to encode a new long description just to look up a chapter.

[Validation](../results/cone_val_summary.csv) · [Batch and single requests](../results/cone_test_summary.csv) · [Decisions](../results/cone_test_comparison.csv) · [Stress](../results/cone_test_checks.csv) · [Every round](../results/cone_test_times.csv) · [Writer](../src/cone.py) · [Reader](../native/cone.cpp)
