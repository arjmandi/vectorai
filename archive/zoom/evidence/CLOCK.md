# A million resolutions and the information they actually expose

**A much larger field can be read efficiently when few decisions change.** Across 1,953 questions, 1,048,577 times per question produced an average of just **58.76 runs** of identical top-32 sets. Even a selector that knew the correct evidence and picked the best moment on every trajectory could recover the complete set on only 401 questions out of 1,861. Ordinary BM25 recovered 578 without that knowledge.

[Question and precedents](../CLOCK.md) · [Frozen comparison](../CLOCK-TEST.md) · [Proofs §§162–164](../THEORY.md#162-a-certificate-for-all-observation-times-between-two-calculations) · [Reproduction AD](../REPRODUCE.md)

## 1. What was scaled?

Each of 92,372 paragraphs in 20 editions has a 512-coordinate static representation. The reader receives a question without a book identifier. With $D$ the paragraph matrix and $q$ its question direction, begin at $s(0)=Dq$ and follow
$$
 \dot s=-DD^{\mathsf T}s/\|D\|_2^2 .
$$
The possible 8,532,586,384 paragraph interactions are implicit in the matrix product. The equivalent 512-dimensional eigensystem gives the exact represented score at any requested time. A large mode decays rapidly, making this a controlled change to the scoring function. Neither the number of retained addresses nor the amount of visible text changes with time.

The output of this test is the set of 32 addresses for each $t_j=256j/N$, from zero to $N$. It does not expose rankings within a set, a nested summary or every real-valued score. No bitmap is drawn. A second deliberately large synthetic problem has 1,048,576 rows, 64 active coordinates and 1,048,577 observation times. This makes **1.10 trillion possible scalar observations per synthetic question**. That is a specification size. The algorithm avoids most evaluations.

## 2. A proof across an interval

Between two times, use a straight line or a cubic determined by the two endpoint scores and slopes. Known bounds on the second and fourth derivatives give an error band containing every represented score curve. If an outsider cannot enter anywhere within the interval, remove it for that interval. If the full top set is fixed, store a single run. Bisect only where uncertainty remains. Exact duplicate vectors use a common score and a deterministic tie order. The initial prototype had a rounding disagreement on duplicates and was corrected before the comparison.

We also timed two direct methods. Matrix multiplication batches requested times. A stronger control first projects the time-varying query directions into a small basis, then reevaluates any ambiguous observation with the full basis. All methods pay for producing the run representation. A separate first probe selected implementation parameters. It is excluded from the following panel.

| Times per question | Full product | Direct projection | Straight-line bound | Cubic bound |
|---:|---:|---:|---:|---:|
| 17 | **0.466 s** | 0.480 s | 0.511 s | 0.507 s |
| 65 | 0.810 | 0.725 | 0.585 | **0.570** |
| 257 | 2.386 | 1.578 | 0.730 | **0.674** |
| 1,025 | 8.930 | 4.687 | 0.804 | **0.751** |
| 4,097 | 34.804 | 16.632 | 0.847 | **0.785** |
| 65,537 | Unmeasured | Unmeasured | 0.861 | **0.841** |
| 1,048,577 | Unmeasured | Unmeasured | 0.912 | **0.908** |

These are the totals for eight directions from different test streams with the index available. At 4,097 times the cubic was **21.18× [18.55, 24.33]** faster than the projected direct calculation and **1.079× [1.039, 1.119]** faster than the linear bound. Including shared setup of 15.77 seconds reduced those gains to **1.96×** and **1.004×**. At a million intervals the advantage over the linear bound was 1.004× [0.960, 1.043]. These small panels measure variation among the probes, not a population-wide speed guarantee.

The two adaptive algorithms agreed at every time. All four agreed at every vertex through 4,097. For larger grids we checked the coarser slice, both sides of detected transitions and a sample of other times against direct calculations. There were no mismatches in 1,712 direct witness checks on the eight finest library trajectories. The proof uses real arithmetic. The numerical checks do not constitute exhaustive direct scoring of a trillion entries.

[Timing](../results/clock_summary_library.csv) · [Paired ratios](../results/clock_diff_library.csv) · [Witnesses](../results/clock_witness_library.csv) · [Source index](../results/clock_index_library.csv) · [Code](../src/spectral_path.py)

For **four synthetic** directions at the largest resolution, the cubic computation took 1.062 s and the line 1.465 s, a 1.38× ratio, reduced to 1.08× with preparation. The mean number of runs was 281.5. Integer run records occupied 148,632 bytes total. These synthetic times support the scaling argument only. We did not extrapolate a direct-product runtime.

[Synthetic setup](../results/clock_index_large.csv) · [Timing](../results/clock_summary_large.csv) · [Ratios](../results/clock_diff_large.csv) · [Numerical witnesses](../results/clock_witness_large.csv)

## 3. What did those resolutions buy the reader?

All 1,953 independent library queries took 216.35 s of path computation. Each result stores the first observation of each run and the 32 IDs. The 114,754 runs occupy 15,147,528 bytes before file compression. A literal array repeating those IDs at every time would take 262,127,472,768 bytes. Both representations depend on a separate index and the original source for text. This comparison measures avoided repetition of a computed output.

| Address selection | Mean passages | Complete sets from 1,861 | Rate |
|---|---:|---:|---:|
| Raw static score | 32 | 328 | 17.62% |
| Best single time with answers supplied, 1,025 times | 32 | 401 | 21.55% |
| Best single time with answers supplied, 1,048,577 times | 32 | 401 | 21.55% |
| BM25 | 32 | **578** | **31.06%** |
| Union across the entire finest trajectory | 75.07 | 412 | 22.14% |
| Raw static, equally many per query | 75.07 | 450 | 24.18% |
| BM25, equally many per query | 75.07 | **701** | **37.67%** |

The best-time rows are unattainable diagnostics unless a separate selector can recognize the right time. A continuously changing score can be a poor way to choose the next fact. The union took more than twice the display budget and still lost to a same-size direct ranking. All 20 books remained searchable, with primary relevance evaluated on 19 streams with aligned questions. The [learned title and paragraph approach](LIBRARY.md) addresses the representation and routing problem.

A separate integration test used 160 questions with their titles given. At time 256, refining forward Euler from 256 to 65,536 steps reduced disagreement with the reference set from 47 questions to zero. The primary complete recovery fraction was 13.25% at both endpoints. Increasing numerical precision can be necessary for a particular contract while producing no measurable gain in meaning.

[All trajectory results](../results/clock_relevance.csv) · [Run counts](../results/clock_distinct.csv) · [Charged queries](../results/clock_streams.csv) · [Euler checks](../results/clock_euler.csv)
