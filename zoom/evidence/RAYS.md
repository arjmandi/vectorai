# Can we tell books apart by how attention changes?

**Derivative training helped at ordinary strength and hurt at twice that strength against the strongest selected direct reader.** Both changes also appeared when we measured what distinguished the four books from one another. We tried to identify the right title from a new question. The original, uncompressed attention rule picked *This Side of Paradise* every time. The ordinary nearest-paragraph comparison found the right book for **390 of 406** questions.

[Plan](../RAYS.md) · [Storage and comparisons](../RAYS-FIT.md) · [First two novels](TANGENTS.md) · [Input inventory](../results/rays_inputs.csv) · [Paired uncertainty](../results/rays_effects.csv)

## The scientific question

One chapter of our design replaces a full table of transformer keys and values by a finite attention equation. For a fixed query direction, strengthening it changes the attention distribution. Its derivative tells us which rate of change a good approximation should have. The derivative costs work. Could spending that same effort observing more ordinary outputs do just as well?

We gave every fitted head up to 4,096 products of a weight row with the original 32-column value array. A derivative can consume one such product. Some controls use only 2,048. This matches the main contribution of reading the teacher's values at the high allowance. It does not equalize the cost of computing logits, extracting the derivative or learning the approximation. We kept both output and derivative targets separate from the new questions. We trained using directions from *The Call of the Wild* and selected settings on *Through the Looking-Glass*.

Now let each of 406 questions address each of four **whole books**. We use 10,912 question-token directions and 537,196 positions from *Sense and Sensibility*, *The Adventures of Sherlock Holmes*, *This Side of Paradise* and *Anne of Green Gables*. Each head uses a final MiniLM projection over local blocks and we expose an unmasked read across those blocks. The experiment concerns this specified operation. It does not emulate all the contextual layers of a transformer on a half-million-token sequence.

## The main comparison

| Relative error | Derivative | Direct | Difference in points | Adjusted interval |
|---|---:|---:|---:|---:|
| Response, ordinary | 5.62% | 7.14% | −1.53 | [−1.55, −1.50] |
| Difference between books, ordinary | 10.70% | 13.02% | −2.32 | [−2.37, −2.27] |
| Response, twice as strong | 14.45% | 13.42% | +1.03 | [+0.97, +1.09] |
| Difference between books, twice as strong | 20.07% | 18.66% | +1.42 | [+1.31, +1.51] |

We divide total squared discrepancy by total reference energy and take the square root. For between-book changes we use all six paired differences for the same query. Smaller values are better. Intervals use 20,000 paired within-title resamples of whole questions with four-comparison adjustment. They condition on these books and this encoder. In particular, they are narrow because the same probes are used across all methods and titles. They cannot establish a typical effect across new collections.

The primary derivative reader **missed** the 5% ordinary threshold and **met** the 15% strong threshold. Its root mean squared error in log mass was 0.0954 and 0.2028 respectively, against 0.1275 and 0.1661 for direct. Its response was more accurate at each sampled strength from 0.5 through 1.5. The direct reader led from 1.75 through 2.5. One cannot infer a unique crossover between samples.

[All seven strengths and 41 readers](../results/rays_scores.csv) · [Exact selection](../results/rays_winners.csv) · [Sizes](../results/rays_size.csv)

## What do derivatives add if the directions are identical?

Keep 256 stored rows, 512 learning steps and a final value fit using outputs only. Allow the same output regularization search. This separates the training of the keys from the final fit of their values. These are diagnostic results after the primary comparison.

| Training observations | Directions | Response at 1 | At 2 | Book difference at 1 | At 2 |
|---|---:|---:|---:|---:|---:|
| Outputs at 1 and 1.5 | 1,024 | 5.35% | 16.89% | 9.93% | 22.26% |
| Same with derivatives | 1,024 | **4.55%** | **14.76%** | **8.56%** | **19.99%** |
| Close pairs around 1 and 1.5 | 1,024 | 5.33% | 16.72% | 9.91% | 22.08% |
| Four strengths from 0.75 to 2 | 1,024 | 6.65% | 15.37% | 12.33% | 21.17% |
| Outputs at 1 and 2 | 1,024 | 7.90% | 15.28% | 14.61% | 21.43% |
| Same with derivatives | 1,024 | 6.58% | 14.67% | 12.58% | 20.80% |
| Outputs at 1 and 2 | 2,048 | 7.08% | 13.37% | 12.94% | 18.61% |
| Outputs at 1 only | 4,096 | 3.08% | 24.98% | 5.41% | 30.17% |

One row meets both response thresholds. Selecting it now would use information from the evaluation panel. It is a hypothesis for new data. The ordinary-only fit gives a useful warning. It had the lowest error at the strength where it was trained and a large error elsewhere. Fitting the value at many more directions does not automatically predict how it changes.

The direct selector chose **more directions at both endpoints** on all 48 heads. It chose 256 binary16 rows on 47 heads and 128 binary32 rows on one head. That one book paid two extra bytes for its mixed layout. Constraining all direct choices to 256 rows gives 7.08% and 13.37% ordinary and strong errors, so the tradeoff persists. The derivative selector chose 19 fits trained at 1 and 1.5 and 29 trained at 1 and 2. With half as many rows at higher precision the derivative family reached 7.25% and 16.26% at the same storage. Every single-format book uses 399,360 coefficient bytes. If unpacked to binary32 the 256-row coefficients use 798,720 bytes.

## Identifying the title is another problem

Sum the log of mean exponentiated key scores over query tokens and heads. Dividing by the number of source positions removes a simple length factor. The uncompressed reader, the derivative reader and the direct reader agreed on all 406 top choices at both main strengths. Each scored **77 of 406**. Those were the 77 questions from the same title. Perfect fidelity to this decision rule gave less accuracy than a constant guess of the most represented book, which has 120 questions.

| Control signal | Correct book out of 406 |
|---|---:|
| TF-IDF across whole books | 342 |
| TF-IDF, best paragraph | 282 |
| Hidden-state centroid | 360 |
| BM25, best paragraph | 369 |
| Hidden-state cosine, best paragraph | 390 |

This failure concerns the particular additive score. It does not show that the full vectors contain no identifying information. The [passage gradient experiment](BEARINGS.md) changes what the reader is asked to return. [All origin counts](../results/rays_origins.csv) include per-title agreement and top-two hits.

## Scale and verification

The [search](../results/rays_grid.csv) evaluated 220 candidate fits per head over 48 heads. Each head shared [12,288 distinct training responses, 3,072 derivatives and 1,024 selection rows](../results/rays_heads.csv) across options. The sum of the 48 [total stage times](../results/rays_timing.csv) was 1,241.86 seconds under shared load, including 741.64 seconds to prepare training labels. Projection added [170.49 seconds for books and 3.68 for questions](../results/rays_encoding.csv). These are compilation costs, not the cost of one deployed read.

The [reference check](../results/rays_audit.csv) covered **492,398,151,168** combinations of head, query position, source position and strength. We reused each dot product along seven strengths, so this is not a count of independent matrix products. Center each row at its maximum and exponentiate once at quarter strength. The nonnegative powers 2, 4, 5, 6, 7, 8 and 10 give the required weights. Their normalization and the known maximum recover the trajectory and log mass. On seven check rows per head, book and strength the worst absolute discrepancy with a separate direct calculation was below $8\times10^{-14}$. This check tests numerical evaluation. The much larger modeling errors and the book selection failure remain.
