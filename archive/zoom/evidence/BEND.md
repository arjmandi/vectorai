# Where a finer field makes a measurable difference

**For 75 of 949 descriptions, the same chapter won at both ends of the attention range, yet another chapter won inside it.** Even checking 65 exact points showed fewer changes than the interval method proved for 21 descriptions. The new record established a winning chapter over 99.918% of the requested range. It left the uncertain regions visible.

[Question](../BEND.md) · [Test plan](../BEND-TEST.md) · [Original equation](ORIENT.md) · [Proofs](../THEORY.md#753-an-inexpensive-polynomial-with-a-uniform-error-for-the-whole-interval) · [Rebuild](../REPRODUCE.md#ij-certify-the-chapter-throughout-an-interval)

## How to read one point

One reader preference varies from zero to four. It controls how much to concentrate on passages the learned writer expects to matter. We used the same original book vectors, fitted weights and questions as [before](ORIENT.md). For each chapter the writer keeps eight directions together with local polynomial approximations to the response and upper bounds on the omitted part. A reader opens directions as needed and rules out candidates whose best possible score falls below a rival's worst possible score. This version splits the representation into eight pieces, which avoids paying for the error at the other end of the range when inspecting one point.

| Method | Bytes per chapter | Agrees with full winner | Bound proves winner | Median ms for 949 |
|---|---:|---:|---:|---:|
| Previous, six directions | 21,992 | 949 | 937 | 22.32 |
| New, always read eight | 16,896 | 949 | 949 | 55.25 |
| **New, adaptive** | **16,896** | **949** | **949** | **19.65** |
| Interpolate eight unit vectors, double precision | 24,576 | 946 | None | 29.23 |
| Interpolate ten, matrix multiplication | 15,360 | 943 | None | 1.76 |
| Interpolate eleven, matrix multiplication | 16,896 | 947 | None | **1.75** |

The adaptive method spent 125,729 of 404,640 possible projections, **31.07%** [29.85, 33.09]. On validation it certified 1,312 of 1,312 at 31.85%. It met the certification and projection targets, but was only 1.14 times as fast as the earlier analytic reader. An ordinary batched matrix multiply at the same storage ceiling was **11.22 times faster** and missed just two winners. No unverified interpolation in the comparison achieved 949 of 949.

All times are five-round CPU medians after warmup, with each book's requests grouped. The 7,890,432-byte test record cost 0.718 seconds of preparation and 0.012 seconds to reopen. Preparing the analytic version cost 0.605 seconds. Given those measurements the adaptive reader needs about 40,026 requests at this mix to recover the extra preparation time compared with the analytic method. The cost of the earlier learned writer is shared. Encoding the 949 distinct descriptions cost **49.79 seconds**. Faster arithmetic on an existing request makes little difference there.

[All point controls](../results/bend_test_points_summary.csv) · [Paired uncertainty](../results/bend_test_limits.csv) · [Cost](../results/bend_test_clock.csv) · [Crossover](../results/bend_test_prices.csv) · [Validation](../results/bend_val_points_summary.csv)

## How to read all intermediate settings

Each interval has a lower and upper score for each chapter. If the same chapter wins throughout, store it and stop. If several could still win, discard the provable losers and split only that interval. Stop after twelve bisections of each initial piece. **An unresolved interval is a valid result.** The proof in [§755](../THEORY.md#755-a-certificate-for-every-setting-of-one-control) is in real arithmetic. The implementation uses a numerical allowance. We checked winners against the full formula at fixed locations, each request and the midpoints of the accepted intervals.

| Maximum splits | Intervals examined | Chapter bounds checked | Range identified |
|---:|---:|---:|---:|
| 0 | 7,592 | 404,640 | 58.944% |
| 2 | 20,666 | 440,380 | 88.149% |
| 4 | 35,214 | 471,528 | 96.840% |
| 6 | 50,702 | 503,106 | 99.166% |
| 8 | 67,620 | 537,076 | 99.742% |
| 10 | 90,354 | 582,574 | 99.883% |
| 12 | **137,562** | **677,002** | **99.918%** |

At four splits, uniform subdivision examined 121,472 intervals and 6,474,240 chapter bounds. It gave the same covered length in 1.359 seconds versus 0.105 seconds adaptive, a **12.90×** difference for that computation. At twelve, a complete uniform final grid would have 31,096,832 intervals and 1,657,405,440 chapter comparisons. Those last two counts are calculated. We did not time the full uniform grid at that depth.

We obtained 47,211 accepted leaves and 25,366 unresolved leaves. The accepted portion contained all 949 assigned settings. Across the accepted leaves the reader made 47,211 midpoint checks, 78,359 fixed-grid checks including both sides of shared boundaries, and 949 checks at individually requested settings. All passed. It established at least 1,819 winner changes in 773 requests. It cannot rule out additional switches in the unresolved regions. The fraction of the interval covered is 99.918% [99.903, 99.934] over requests, with uncertainty by resampling books. Validation coverage was 99.901%.

[Refinement](../results/bend_test_levels_summary.csv) · [Uniform checks](../results/bend_test_uniform_summary.csv) · [Whole paths](../results/bend_test_paths_summary.csv) · [Validation](../results/bend_val_paths_summary.csv) · [Individual intervals](../results/bend_test_leaves.csv.gz)

## Which work can we reuse?

Once built, a path for one description used an average 1,534 bytes for the interval indices, winners, remaining counts and depths. It can return a winner or uncertainty at a new setting. A new description requires another path. A coarse drawing can also be stored. Comparing against that alternative requires reporting both reliability and construction cost.

| Settings per request | Direct eleven-vector grid | Build path once | Look up path | Range proved wrong for nearest grid point |
|---:|---:|---:|---:|---:|
| 65 | 79.84 ms | 131.51 ms | 0.63 ms | 0.809% |
| 257 | 105.37 ms | 131.51 ms | 1.62 ms | 0.336% |
| 1,025 | 207.81 ms | 131.51 ms | 5.39 ms | 0.250% |

For the first 65-point display the direct grid was faster. For 1,025 points the path including construction was 1.52 times faster. Reusing the path cost only the lookup column. Reopening an already stored grid is also cheap. The 1,025-point grid still gave at least one provably wrong region on 690 requests. The estimated total wrong fraction lies between 0.250% and 0.332% when unresolved lengths are included. Increasing grid density cannot repair an error in the original approximation. [Raster comparisons](../results/bend_test_raster_summary.csv) · [Reuse](../results/bend_test_repeat.csv)

## What is the semantic gain?

At the 949 assigned points the original equation found the right chapter on 379 requests, or **45.18%** after first weighting by chapter and then book. The continuous results let us bound the expected value for a setting drawn uniformly from the entire range. Counting every unresolved region first as incorrect and then as correct yields **42.39% to 42.47%** with those same weights. That is an uncertainty interval from computation on these books. It excludes sampling error. Resampling the books gives much wider limits. Fixing the setting at one, the best of eight tried values on this sample, achieved **54.04%**. The resolution study therefore supports a more accurate account of *how an answer changes*. It does not show that making attention more concentrated improves the answer.

[By book](../results/bend_test_books.csv) · [Fixed preferences](../results/bend_test_settings.csv) · [Reader](../src/bend_reader.py) · [Implementation](../native/bend.cpp)
