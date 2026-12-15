# Can we keep a book's passage scores in 399,360 bytes?

**We met the numerical target and missed both reading targets.** The selected memory preserved 68.13% of the original eight addresses on average. We wanted 80%. It showed all the marked sources on 123 of 406 questions, versus 140 with the full table. A simpler correction derived from two derivatives of the log partition recovered 139 complete answers. That last result is diagnostic. The agreed selection procedure chose the other reader.

[Before fitting](../COMPASS.md) · [Menu and selection](../COMPASS-FIT.md) · [What the original scores mean](BEARINGS.md) · [Derivation](../THEORY.md#413-a-correction-that-can-be-read-once-per-question) · [Rebuild the records](../REPRODUCE.md#dg-compile-a-passage-function-within-399360-bytes)

## What is left when we remove the original V projections?

In the earlier calculation a term had a different contextual vector every time it appeared. We replaced those vectors with a **shared word table** plus a correction for each paragraph. The word table came from two different books. The first part of the score uses the token codes of the paragraph and a fixed exponential weighting of token matches. The second part is a dot product with a compact passage vector. For an entire question we need that second comparison only once per passage.

Three options had the same allowance. One stored only a fitted passage vector with the document frequencies needed to weight a new query. A second stored token codes, a mean or maximum of shared word scores and its fitted correction. The third kept the codes and a finite-strength exponential average with a correction. For each option the writer could use 2,048 training probes and choose the precision on 512 others. None were questions from these books.

We also tried a different way of using the equation. At zero strength the first derivative of a log partition is its mean score. A common shift to all positions in a passage can match that derivative **in every direction**. An additional scalar can match the average second derivative over isotropic directions, when the variance ratio is attainable. We stored quantized, projected versions. This correction requires no practice questions to estimate the full-dimensional coefficients.

## What survived in a new question?

| Reader | Centered error | Same addresses at 8 | Any mark at 3 | All marks at 8 | All at 32 |
|---|---:|---:|---:|---:|---:|
| Original contextual V | 0% | 100% | 79.31% | 34.48% | 44.83% |
| One fitted vector | 35.62% | 20.97% | 16.50% | 6.90% | 15.52% |
| Maximum and fitted correction | 23.83% | 55.30% | 66.26% | 26.85% | 35.22% |
| **Finite strength, selected fit** | **18.38%** | **68.13%** | **73.15%** | **30.30%** | **39.41%** |
| Finite strength, no correction | 69.82% | 56.93% | 78.57% | 32.51% | 44.33% |
| Fit a shift, fixed lexical weight | 21.01% | 72.60% | 76.60% | 32.27% | 41.87% |
| Match the initial slope | 28.92% | 75.31% | 78.82% | 32.76% | 44.33% |
| Match slope and average curvature | 28.79% | 74.38% | 82.51% | 34.24% | 44.83% |

[All scores and four-source cases](../results/compass_scores.csv) · [Six paired contrasts](../results/compass_pairs.csv) · [Selected precision for each title](../results/compass_choices_test.csv)

Centered error compares the entire estimated score vector with the original after removing a common offset separately for each question. We take the square root of the sum of squared discrepancies divided by the sum of squared centered reference scores. Overlap counts common addresses divided by eight. It does not check order or correctness. Independent double-precision evaluation reproduced the earlier original top sets at 1, 3, 8 and 32 for all 406 questions.

The selected equation reduced error by **17.25 points [16.55, 17.98]** against one fitted vector and by **5.45 [5.20, 5.71]** against the best alternative lexical statistic. The corresponding improvements in address overlap were **47.17 [44.61, 49.81]** and **12.84 [10.99, 14.72]**. Against full V the selected reader lost 6.16 points [2.46, 10.10] on finding any source at three and **4.19 [1.72, 7.14]** in completion at eight. The last interval excludes the one-point loss allowance. These intervals share 20,000 paired within-title question resamples with six-comparison adjustment. They condition on four books already studied in other experiments.

The selected reader showed 721 words on average at eight, compared with 747 for the original and 781 for the curvature correction. For the 105 four-source requests, each of those three readers completed just **one** answer at eight. The result also leaves the earlier learned reranker ahead overall. A fitted pure vector optimized for these particular response probes is a poor proxy for a separately trained retrieval encoder.

## What did we pay?

| Title | Original V bytes | Chosen record | Per-passage coordinates | Error | Overlap |
|---|---:|---:|---:|---:|---:|
| *Sense and Sensibility* | 116,840,448 | 397,590 | 208 | 17.12% | 69.79% |
| *The Adventures of Sherlock Holmes* | 102,825,984 | 390,332 | 160 | 18.90% | 66.71% |
| *This Side of Paradise* | 87,628,032 | 397,417 | 160 | 16.96% | 69.81% |
| *Anne of Green Gables* | 105,272,064 | 393,046 | 232 | 21.82% | 66.46% |

All four choices stored four-bit corrections. The 1,578,385 bytes of records also include ID codes, boundaries, coefficient scales, biases, lexical weights and a header. The [shared dictionary and basis](../results/compass_global.csv) cost **24,621,290 additional bytes**. Counting those once for all four titles reduces a 261.39× ratio against the original V arrays to **15.75×**. Both exclude the query encoder, the original text required for verbatim citation and the reader program. A library using only passage vectors can omit the word table. Ordinary text compression solves another problem.

The [complete fit searches](../results/compass_book_test.csv) took 105.32 seconds on a single CPU thread under shared load, including the 71 candidates per book. Shared preparation took 1.44 more. Earlier [source projection](../results/rays_encoding.csv) took 170.49 seconds and question encoding 3.68. These operations are separated across runs. [Per-record times](../results/compass_reads.csv) use projected questions on hand. Neither the ratio of array sizes nor the ratio of individual evaluation times is a service speedup.

## Why did fitting the responses hurt retrieval?

There is a large shift in the input distribution. The training texts covered 5,942 WordPiece types. Between 37.52% and 42.41% of the [question weight](../results/carriers_coverage.csv) landed on types absent from those texts. The fitted reader reduced the shared-word contribution to an average factor of 0.68 to 0.71 on the four books. It was good at reproducing broad variation, while the initial-slope rule retained more of the leading addresses. This is a plausible explanation to test. The next comparison [uses the encoder to fill every vocabulary row](../CARRIERS.md) and changes the probes separately.
