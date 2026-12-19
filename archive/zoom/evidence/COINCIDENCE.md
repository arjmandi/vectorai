# When should a repeated clue count twice?

**Eight passages benefited from asking whether two words describe the same local event. Thirty-two did not show a reliable benefit.** With the ordinary title selector and the same additional static features, the interval calculation found all the required evidence in 601 of 1,861 questions at eight passages. Its direct control found 576. On the full cost panel it ran more than twice as fast as the prior qualifying contextual reader. A stronger control trained on the same features with a contextual encoder recovered 28 additional complete answers at 32 passages.

## 1. Science

Suppose a character asks for a glass and the host offers wine. Occurrences of *glass* and *wine* in the same event are evidence of a relationship. Repeating *wine* in that conversation should have a different effect from mentioning it again after a chapter break. We can make that intuition quantitative without labeling sentences as events.

Assume boundaries fall independently between adjacent words. Two positions separated by $g$ original word gaps stay in the same segment with probability $e^{-g/L}$. We use $L=2,8,32$ and preserve skipped words in the distances. Each set of distinct query terms earns its weight once per segment containing every member. A later *wine* can complete a new event only if at least one cut separates it from the previous *wine*. The relevant probabilities depend on the last occurrences of the other terms. [The derivation](../THEORY.md#180-what-counts-as-a-local-event) sums the expectation over every boundary pattern and even over higher-order sets without enumerating them. [Tiny instances](../tests/test_coincidence.py) compare with an exponential reference.

The motivation overlaps with [positional language models](https://experts.illinois.edu/en/publications/positional-language-models-for-information-retrieval/), [string kernels](https://www.jmlr.org/papers/v2/lodhi02a.html) and [lexical interaction](https://aclanthology.org/2021.naacl-main.241/). The specific experiment here isolates the additional value of crediting a combination at most once per inferred interval, including an observation of which word completes it first. It cannot establish that the inferred boundaries match human judgments of events.

## 2. Architecture

Use the previous [hidden-title service](LIBRARY.md). A classifier ranks books and a fixed 90% cumulative probability rule authorizes searches. The selected static reader uses lexical features, the SSE v2 word table, sparse Shimmer expansion, two spectral projections, positions and saturated pairs. The contextual version also encodes each question once using BGE. Six input combinations each have six trained variants, from direct scores through higher-order word groups. Each sees up to 512 candidate passages per opened book. Fitting used 16 earlier books and the same positives and sampled negatives within a feature family. The [eight-title selection](../results/coincidence_choice.csv) chose the static pair variant with combined utility 0.74021 against 0.73780 for direct and 0.73571 for repeated pairs.

The final shelf contains 20 books and 1,953 requests. Scores use 1,861 questions from 19 books with all marked source paragraphs mapped to the downloaded editions. Three questions admit more than one text location. Time and storage cover the rest too. Complete means every marked paragraph, coverage the fraction recovered. Both are percentages. These are evidence retrieval outcomes. Many views would exceed a short reading budget.

| Reader | Complete at 8 | Coverage at 8 | Complete at 32 | Coverage at 32 | 1,953 searches | Preparation |
|---|---:|---:|---:|---:|---:|---:|
| Earlier static | 29.88 | 55.62 | 42.18 | 68.73 | 4.52 s | 27.34 s |
| Static with expansion and filters | 30.95 | 57.29 | 43.90 | 70.50 | 6.75 s | 40.23 s |
| Same plus weighted repeated pairs | 31.33 | 57.89 | 43.95 | 70.44 | 7.90 s | 42.62 s |
| **Same plus distinct pairs per event** | **32.29** | **58.37** | **43.79** | **70.40** | **7.25 s** | **42.62 s** |
| Earlier one-encoding reader | 32.13 | 57.93 | 44.06 | 71.00 | 16.17 s | 1,033.05 s |
| Earlier count reference | 32.51 | 57.86 | 44.49 | 71.22 | 49.99 s | 1,032.83 s |
| New contextual direct | 33.42 | 59.87 | 45.30 | 71.71 | 17.73 s | 1,045.94 s |
| New contextual repeated pairs | 33.05 | 59.82 | 45.57 | 71.82 | 17.96 s | 1,048.33 s |

[All 26 methods](../results/coincidence_live_test.csv) · [Per-title scores](../results/coincidence_live_test_books.csv) · [Paired uncertainty](../results/coincidence_live_test_diff.csv)

At eight passages the event reader gained **1.34 percentage points** over direct, paired 95% interval [0.77, 1.97], with 34 gains and 9 losses. It gained **0.97** [0.30, 1.75] over repeated pairs. All leave-one-title-out contrasts had a positive sign at that depth. At 32 the corresponding differences were −0.11 [−0.92, 0.89] and −0.16 [−0.86, 0.53]. Against the stronger contextual direct model the gaps were **−1.13** [−2.05, −0.23] at eight and **−1.50** [−2.78, −0.06] at 32. The 5,000 resamples use whole titles. These are pointwise exploratory intervals after several studies of this library.

Under a [1,024-word single view](../results/coincidence_live_test_quality.csv), complete recovery was 31.92%, below 32.24% for the matched static direct reader and 34.07% for contextual direct. The event model's nested 256, 512, 1,024 and 1,536-word views scored 19.88%, 26.49%, 31.81% and 34.93%. [Masking names](../results/coincidence_test_masked_quality.csv) reduced complete recovery at 32 addresses to 18.38%, against 18.59% for matched direct and 19.13% for contextual direct. Name dependence remains substantial.

## 3. Engineering

The event model opened 3,504 books across the 1,953 calls, touching about 15.78 million paragraph positions. It required 592 MB in indexed assets, including 149 MB for the additional positions, expansion and projections. Positions cost 2.39 seconds of preparation, expansion 10.73 and the filters 2.32. Model tables are shared across collections. The [preparation accounting](../experiments/coincidence_times.py) reuses the measured publication ledger and charges this run's loads. Treat it as a sum of measured components, with no uncertainty estimate for rebuilding the collection.

The worst of four point deficits was 0.82 points against the count reference and 0.45 against the earlier dual reader. The matched static direct and distance-only controls failed that original one-point screen. The **cheapest earlier qualifying single-encoding** implementation took 16.17 seconds, yielding **2.23×** [1.90, 2.58] in repeated search, **21.04×** [20.71, 21.32] with preparation (49.87 vs 1,049.22 seconds). The new contextual direct control took 17.73 seconds. Its 2.45× ratio fails the stronger quality screen. The 16 paired request blocks capture variation in these queries on this machine. A faster contextual device, a new corpus or another point on the quality curve can change the conclusion. The [arithmetic check](../results/coincidence_live_test_check.csv) found one change in the ordered top 32 for the fast static version, zero changes to either returned set and zero changes to the word-limited outputs. See [the corrected offline scoring rule](../CLARIFICATIONS.md).

[Every block](../results/coincidence_live_test_blocks.csv) · [Timing contrasts](../results/coincidence_live_test_ratio.csv) · [Writer costs](../results/coincidence_build_test.csv)

## 4. How far did the grid go?

For each inter-word gap the differential equation is $s'=-s/L$, $s(0)=1$. Apply forward or backward Euler on a uniform grid of substeps per word. Use the exact power of the numerical update. This explores very fine grids without materializing trillions of samples. Compare 43,057,152 positional measurements and the actual answers. The first six rows below use forward Euler.

| Substeps per word | Largest feature error | Changed sets at 8 | Changed sets at 32 | Complete at 32 |
|---:|---:|---:|---:|---:|
| 1 | 3.335 | 472 | 1,006 | 43.90% |
| 4 | 0.738 | 195 | 498 | 43.85% |
| 16 | 0.181 | 63 | 132 | 43.79% |
| 64 | 0.0449 | 17 | 30 | 43.79% |
| 4,096 | 0.000700 | 0 | 0 | 43.79% |
| 1,048,576 | 0.00000382 | 0 | 0 | 43.79% |
| Exact exponential | 0 | 0 | 0 | 43.79% |

The coarsest numerical approximation accidentally gained two complete answers. Both solvers recovered every original top-8 and top-32 set at 4,096 and every measured tree output at 1,048,576. The same field at four times the length changed 1,821 sets of 32. Removing the cuts entirely changed 1,904 and reduced complete recovery to 42.88%. **Changing the assumed duration of an event changes the representation.** Increasing solver accuracy converges to the consequences of that assumption. It offers no guarantee that the assumption describes the book.

[All grids and scale controls](../results/coincidence_grid.csv) · [Next test of paraphrases](../CLUES.md)
