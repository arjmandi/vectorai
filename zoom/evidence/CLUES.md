# Can we search for two ideas in the same scene?

Suppose a question asks where someone hid something, and why. A passage matching the hiding place and the motive together is promising. Finding the location in one scene and a similar motive three chapters later can be misleading. We tested the simplest version of this distinction using two halves of each question. **It made the computed field more stable once we fixed a rounding error. It did not give a clear gain in retrieval.**

[Question](../CLUES.md) · [Frozen choices](../CLUES-FIT.md) · [Selection](../output/clues/policy.json) · [Proofs](../THEORY.md#187-do-both-clues-fall-inside-the-same-event) · [Numerical follow-up](../CLUE-STABILITY.md)

## 1. What changes mathematically?

For each 16-piece region of a paragraph, measure the positive cosine similarity to the two parts of the question. A possible scene is a run of regions. For each half take its best match in the scene. The weaker of the two scores is the scene's joint value. The stronger alternative that requires both matches to occur within one region takes the best single-region minimum. Their difference quantifies how much an interpretation depends on combining separate observations.

Model a scene boundary as a random cut. At scales of one, two and four regions the probability of staying together through a distance $d$ is $\exp(-d/L)$. We take expected totals divided by the expected number of scenes. A separate model only receives the two halves' separate dynamic scores and the whole question's. A fixed control averages matches in ordinary groups of 1, 2, 4 and 8. Splitting a question down its middle is a weak proxy for distinct semantic roles.

## 2. Did retrieval improve?

As in the [earlier word experiment](COINCIDENCE.md), the title is hidden. Charge 1,953 requests over 20 books and grade 1,861 eligible questions over 19 of them. The percentages below weight each question equally. The time column includes creating the book representations and searching. Each method uses a model selected or specified before measuring the final shelf, which was also used for earlier research.

| Method | All sources at 8 | All at 32 | Search s | Total s |
|---|---:|---:|---:|---:|
| Earlier static word pairs | 32.29% | 43.79% | 5.58 | 45.09 |
| Static with fixed regions | 31.81% | 44.06% | 9.48 | 62.99 |
| Static with separate scores | 31.38% | 44.06% | 10.17 | 63.68 |
| Static with joint scores | 31.97% | 43.47% | 10.85 | 64.36 |
| Contextual with fixed regions | 33.37% | 45.73% | 17.14 | 1,076.18 |
| Contextual with joint scores | 33.26% | 45.30% | 18.39 | 1,077.43 |

The [eight-book selection](../results/clue_choice.csv) favored the separate version within the static family and a global version with the contextual encoder. The question here is whether the specific mathematical change helps in matched 512-candidate models. Against fixed regions the joint score gained 0.16 points at eight [−0.60, +0.91] and lost 0.59 at 32 [−1.34, +0.16]. Against separate signals it gained 0.59 [−0.16, +1.37] and lost 0.59 [−1.43, +0.22]. These are paired title bootstrap intervals. With names masked the static joint model recovered only 13.22% at eight, compared with 13.49% for fixed groups.

[Matched contrasts](../results/clue_matched_test_diff.csv) · [Live totals](../results/clue_live_test.csv) · [Masked questions](../results/clue_matched_test_masked_quality.csv)

## 3. What happened at a million steps?

The original calculation sometimes subtracted two nearly equal values and gave a negative answer for a quantity we proved nonnegative. One learned tree split was near $5.5 \times 10^{-17}$. Even a small sign error could change the chosen passages.

Integrate a different event. For each threshold, ask whether the segment has a match on each side above that threshold, with **no** region matching both. Sum its nonnegative probability over thresholds. The [proof](../THEORY.md#188-evaluating-the-separated-clue-gap-without-cancellation) gives a short exact scan and a tree sweep with $O(n\log n)$ time for long inputs.

| Forward subdivisions per region | Original scores changed | New scores changed | Original top-32 sets changed | New sets changed |
|---:|---:|---:|---:|---:|
| 2 | 949,114 | 928,044 | 695 | 694 |
| 256 | 48,054 | 11,210 | 31 | 12 |
| 4,096 | 37,646 | 730 | 21 | 1 |
| 1,048,576 | 36,848 | **4** | 20 | **0** |
| $2^{48}$ | 36,040 | **0** | 17 | **0** |

[All resolutions](../results/clue_stable.csv) compare each method to its own exact-survival result over 1,794,048 proposals and 1,953 queries. We evaluated powers of a repeated step analytically. We did not perform $2^{48}$ iterations. Switching formulas itself changed 14 sets at exact survival. Complete recovery at 32 stayed at 43.47%. Clipping near-zero values worked on this panel too, without a general identity. A fresh fit using the corrected feature recovered 43.79%. Dropping the gap and refitting reached 44.12%.

In a [separate stress test](../results/clue_stable_stress.csv) we actually supplied **1,048,576 regions** at once. The threshold sweep took 1.15 seconds for alternating matches and 4.18 seconds for random matches. This is a feasible large calculation. Keeping a learned decision stable and making that decision helpful are different tests.
