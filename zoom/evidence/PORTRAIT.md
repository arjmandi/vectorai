# Can a reader tell two chapters apart?

[Design](../PORTRAIT.md) · [Derivation](../THEORY.md#711-distinguishing-two-chapters-by-exposed-terms) · [Address task](../CHAPTER_RETRIEVAL.md) · [Reproduction](../REPRODUCE.md)

**A clue can be useful twice.** Our primary rule stopped valuing a term after its first appearance. A secondary rule that retained 35% of its previous weight at each new mention raised average chapter identification from **47.29% to 51.55%**. The second rule also scored higher on validation. The result is exploratory. The primary comparison with the best earlier writing method remains inconclusive.

## What was hidden

The writer received a book with chapter boundaries and a model trained on other volumes. For each new passage it asked which alternative chapters might still look like the right one. It favored passages that separated those alternatives. For example, a family name might be useful once while the narrator introduces the cast. Later mentions of a place visited in only one chapter might help distinguish an event there.

The writer committed all three budgets and all 13 rules as [source positions](../output/portrait-positions.npz). Only then did a separate process use the outside descriptions. For each description an independent sentence encoder chose among chapter views from the same book. A fractional score handles ties. First average the descriptions of one chapter, then the chapters of a book, then the books. Test includes **949 descriptions, 467 chapters and 15 books**. Validation includes 1,312 descriptions, 511 chapters and 19 books. Prior experiments on this same test set informed the design.

## When additional words help

| Writer | 64 words | 144 words | 256 words | Mean | ROUGE-L × 100 |
|---|---:|---:|---:|---:|---:|
| Initial scores, frozen | 34.39% | 44.09% | 51.26% | 43.25% | 11.83 |
| Mean distances, once per term | 46.36% | 45.60% | 48.54% | 46.83% | 12.02 |
| Exact overlap, shuffled rivals | 42.03% | 42.68% | 43.31% | 42.67% | 11.85 |
| **Exact overlap, primary** | **43.78%** | **46.05%** | **52.03%** | **47.29%** | **11.90** |
| Exact overlap, 35% retained | 46.75% | 52.71% | 55.18% | 51.55% | 12.13 |
| Earlier chapter specialist with packing | 37.57% | 44.91% | 57.29% | 46.59% | 14.03 |
| Entire chapter, 2,679 words on average | 63.49% | 63.49% | 63.49% | 63.49% | 9.81 |

The full chapter is one uncapped comparison displayed on all three scales. ROUGE-L is averaged over scales. It measures ordered word overlap with a description, and its length penalty is particularly severe for complete chapters. The identification score and this overlap score move differently. The secondary method still lost to the older specialist on overlap at **all three widths**. A reader who wants to recognize a location can want a different view from one who wants to read an account of what happened.

| Primary difference, averaged across scales | Percentage points | Paired 95% interval |
|---|---:|---:|
| Versus best earlier method, reselected per draw | +0.70 | [−5.90, +7.43] |
| Versus remaining mean distance | +0.45 | [−2.74, +4.31] |
| Versus frozen initial scores | +4.04 | [−1.51, +10.43] |
| Versus scrambled rival identities | +4.61 | [+0.44, +9.75] |
| Versus giving repeated clues partial credit | −4.26 | [−8.11, −1.25] |

The intervals come from 10,000 paired resamples of the 15 books. They are descriptive and unadjusted for the exploratory comparisons. The earlier leader differs by budget. If it can change at each width the primary difference is +5.70, +0.14 and −5.25 points respectively. All three intervals include zero. On validation, the primary achieved 47.66%, compared with 52.39% when giving repeated clues some credit.

**Keeping the earlier passage cannot guarantee keeping the earlier answer.** Between 64 and 256 words the primary score rose for 125 chapters, stayed flat for 261 and fell for 81. Allowing repeated clues gave 113 rises, 288 ties and **66 declines**. No earlier words disappeared in either case. The position of a chapter relative to its alternatives can change when every view expands. A 256-word view with repeated clues contains about 19 separated runs on average. Whether a person can follow this much fragmentation remains an open question.

[All widths and controls](../results/portrait_summary.csv) · [Book means](../results/portrait_books.csv) · [Paired uncertainty](../results/portrait_effects.csv) · [Changes](../results/portrait_changes.csv) · [Chapter scores](../results/portrait_chapters.csv.gz)

## Which part uses the differential equation?

For each rival, its remaining overlap follows $\dot z=-h z$. The rate is a sum of distances derived from predicted probabilities that a term would occur in a description. During an opening the rate is constant. Afterward the relative importance of still-confusable chapters changes. No time steps or raster images are needed. Recomputing the overlaps from the product of the retained terms' factors agreed to within $9\times 10^{-16}$. The comparison with a simpler mean distance remains unresolved. The outcome does not establish that the dynamics alone created the gain.

## Cost and checks

Across the test books, 1,198,022 words were inside aligned chapters. Processing all 13 variants together took 21.29 seconds from the loaded editions. Dictionary construction, probability forecasts and chapter features together used 3.00 seconds. The primary selection took another 1.72 seconds, and the variant crediting repetition used 1.61 seconds. The separate evaluation took 429.12 seconds, including the independent model. Timings are local observations with other workloads present. They exclude training and acquiring the editions.

A single rule required **33,132 bytes** of uncompressed bit masks for all test books and all three widths, plus the source editions, the table of reading units and the boundaries. This cost cannot be interpreted as a replacement for the source text. Every selected passage was checked against its character interval and every budget. All 1,401 full-chapter identification and reciprocal-rank entries matched the earlier evaluation. The maximum difference in the full-chapter cosine was $1.36\times 10^{-7}$.

[Costs](../results/portrait_cost.csv) · [Views](../results/portrait_views.csv) · [Evaluator cost](../results/portrait_judge.csv) · [Full-chapter check](../results/portrait_audit.csv) · [Public replay](../experiments/portrait_report.py)
