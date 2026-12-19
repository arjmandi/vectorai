# Can stronger evidence scores overcome a single window?

**They recover much more evidence, up to a point.** On the same learned paragraph prior, a progressive single window returned 21.63% of complete source sets on average across four widths. Separated paragraphs returned 35.52%. Even with the exact source addresses supplied, the strongest single rectangle reached 26.22%. The learned separated rule surpassed this ceiling by **9.29 percentage points** [7.22, 11.39]. With ordered word matching alone it is easy to optimize an irrelevant display.

[Rules](../SUBVIEW-WINDOWS-FIT.md) · [Clarified inputs](../SUBVIEW-WINDOWS-ADDRESS.md) · [Single-window proof](../THEORY.md#275-a-nested-window-over-the-entire-book-by-changes-of-value) · [Reader](../experiments/window_address.py) · [Grading](../experiments/window_grade.py)

## 1. Find the strongest single interval

Each window is an interval of exactly 128, 512, 1,024 or 4,096 whitespace words. It may start in the middle of a paragraph. A paragraph contributes only if completely visible. Every earlier word must stay. Compute the best total predicted credit over all four displays. A second version chooses freely at each width, and a third centers every display on the strongest individual address.

A passage starts earning credit when the moving window covers its last word and stops earning when its first word disappears. This describes the reward by a series of jumps. For an ending window of a given width, the possible starts of a preceding smaller window are consecutive. Take a sliding maximum of its cumulative reward, then add the current reward. A sparse version of this [dynamic program](../native/scroll.cpp) visits only changes of value. The maximizing run advances monotonically, so a moving maximum can never increase the number of constant runs. If there are $m$ proposed passages and $K$ widths, the complete table needs at most order $K^2m+K$ runs. This bound excludes predicting the proposals.

All methods saw the book and question at prediction time. The [complete editions](../VOLUME_TEST.md) include all headings and potential distractors. We reused the earlier predictions without training on these titles. The principal population is 1,861 eligible questions on 19 novels. The larger set includes an overlapping edition and requests with unanswered alignments. Scoring uses first an equal mean within title and then equal weight for each title. At each width we measure the fraction of marked paragraphs visible and the fraction of questions showing every required paragraph. One location suffices for identical alternative copies. Whole locations make this stricter than seeing a relevant phrase.

## 2. Compare the signals at the same four word limits

| Address rule | Fraction | Complete | Detail |
|---|---:|---:|---|
| Center of the book | 0.81% | 0.26% | Ignores question |
| Count question words | 2.67% | 1.22% | Weight by request frequency |
| Count only content words | 7.13% | 3.27% | Same solver |
| Ordered, all words | 6.06% | 1.89% | [Least worst loss over all widths](WINDOWS.md) |
| Ordered, content words | 6.22% | 1.97% | Same objective |
| Ordered content, free | 8.07% | 2.90% | Rechoose each time |
| Sum BM25 over all complete paragraphs | 7.48% | 3.52% | Many short paragraphs can crowd out better hits |
| Sum BM25 within the proposed 512 | 14.26% | 6.99% | Same shortlist as learned reader |
| Center strongest BM25 paragraph in book | 26.03% | 12.98% | Ignores all weaker scores |
| Learned tree | 40.72% | 21.01% | Same proposed 512 |
| Center strongest predicted share | 40.14% | 20.46% | One position |
| Probability of ever visiting | 41.78% | 21.62% | [Path model](PATHS.md) |
| **Expected segment share** | **41.81%** | **21.63%** | Progressive single window |
| Expected segment share, free | 42.35% | 21.71% | Can drop evidence |
| Single window, given answers | 53.94% | 26.22% | Independent ceilings |
| **Separate paragraphs, same scores** | **56.71%** | **35.52%** | Keep earlier passages and skip what cannot fit |
| Separate paragraphs, given answers | 84.55% | 73.98% | Independent ceilings |

The earlier cache's `uses` array is the expected fraction of segments attributed to the paragraph. We verified this identity at each request and computed inclusion probability separately. The [correction](../SUBVIEW-WINDOWS-ADDRESS.md) preceded grading. The paired improvement in fractional evidence using share in a single window was 1.67 points [1.20, 2.26] over centering its best paragraph, 1.10 [0.51, 1.70] over the tree rule and 0.03 [−0.09, 0.15] over inclusion. Allowing independent decisions gained another 0.54 points [0.30, 0.77]. By contrast simply opening separate passages improved fractional coverage by **14.90 points** [13.31, 16.44] on the same scores.

[Comparisons by method](../results/window_evidence.csv) · [By title](../results/window_titles.csv) · [5,000 paired title resamples](../results/window_effect.csv). Intervals are individual 95% follow-up estimates on reused questions. The difference between the two kinds of display is not a comparison of Vectorai to other multi-passage readers.

## 3. The hard spatial ceiling

| Words | Learned one window | Perfect one window | Learned separate | Perfect separate |
|---:|---:|---:|---:|---:|
| 128 | 13.99 | **16.61** | 14.80 | 20.35 |
| 512 | 21.59 | 26.59 | **33.25** | 79.03 |
| 1,024 | 23.12 | 28.44 | **39.75** | 96.53 |
| 4,096 | 27.83 | 33.25 | **54.27** | 100.00 |

Entries are percentages complete. At 128 words, the ideal window is still ahead of the learned separated reader. At the other lengths even this hypothetical window loses. The best separated reader with the answer key is another bound. At 4,096 words the gain of learned separated paragraphs over the one-window ceiling was **21.02 points** [18.09, 24.07] with 19 wins and no losses. On all 1,953 questions including missing coordinates and the additional edition the corresponding values are 52.87% versus 32.35%. The ceiling includes every start, even those unavailable to the reader. Among the 480 four-source questions the corresponding primary results are 12.06% and 3.59%. A price charged per jump reduces the gain. The [linked-excerpt study](GALLERY.md) measures this tradeoff.

A proof helps isolate the bottleneck. A requirement earns at all starts where one acceptable copy lies fully within the current interval. Union these regions before summing. The event where all requirements are present can only become easier as the width increases. Take any successful position at the earliest feasible width, expand it to all wider widths, then fill narrower ones arbitrarily. This proves there is no further nesting penalty on the **highest possible number of complete views**. For the best partial scores, the mean penalty under the answer key was just 0.15 points [0.10, 0.21]. No single nested path is assumed to get both ceilings.

## 4. Price of the calculation

The [native timing](../results/window_timing.csv) contains **13,671** pairs of dense and sparse solver runs, alternating their order. The exact integer objectives, free scores, selected starts and nested decisions agreed throughout.

| Input | Mean items | Dense seconds | Sparse seconds | Speed ratio with title interval |
|---|---:|---:|---:|---:|
| Ordered prior, share | 512 | 7.40 | 0.261 | 28.36 [22.10, 35.81] |
| Ordered prior, inclusion | 512 | 7.37 | 0.223 | 33.04 [25.63, 41.55] |
| Tree predictions | 512 | 7.36 | 0.223 | 32.94 [25.50, 41.61] |
| BM25 on shortlist | 512 | 7.37 | 0.223 | 32.98 [25.56, 41.56] |
| BM25 over all paragraphs | 4,717 | 8.34 | 1.677 | 4.97 [4.46, 5.76] |
| Word frequency, filtered | 3,462 | 8.14 | 1.409 | 5.78 [5.12, 6.48] |
| Word frequency, all | 30,604 | 14.62 | 11.158 | 1.31 [1.28, 1.35] |

The table for learned share stored 3,723 instead of 919,300 entries on average, with about 61 kB versus 7.35 MB of allocated row storage. Working queues, pointers, caller, model and source bytes are separate. A 512-entry prior has a mathematical nearest-grid regret bound of $2.048\cdot10^{-9}$ over the four screens, plus the error of scaling binary floats. The mean is conditional on precomputed scores. Recreating the frozen law, checking the shares and computing inclusion took 2.31 seconds by itself across these inputs. The earlier full-collection retrieval and learned proposal generation are additional costs. A simple centering rule or separated greedy rule also avoids the large dense calculation. These numbers concern the exact optimum under a *single* window constraint.

**Recommendation.** Keep a user's current passage intact as one view of its neighborhood. Let other parts of the book enter through explicit, expandable source links. In these data the ability to cross that distance matters more than a perfect way to position one expanding rectangle.
