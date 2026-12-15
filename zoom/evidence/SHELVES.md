# Can we discard the original source vectors in longer novels?

**Yes for this passage scorer, with a large reduction in stored vectors and a qualification about quality.** On 16 editions, 4.29 million words and 1,547 questions, a 41.54 MB memory took the place of 4.40 GB of source value vectors. It returned all marked evidence in eight paragraphs on **452 questions versus 451** for the original scorer. Fourteen gained complete evidence and thirteen lost it. The stronger trained reranker found 547. Among 404 questions with four sources the compact reader found the whole set **once**.

[Plan](../SHELVES.md) · [Earlier four books](WIDTHS.md) · [Packets](../results/shelves_records.csv) · [All methods](../results/shelves_scores.csv) · [Intervals](../results/shelves_pairs.csv) · [Gains and losses](../results/shelves_flips.csv) · [Reproduction](../REPRODUCE.md#dj-test-the-compact-reader-on-all-sixteen-larger-books)

## What is actually smaller?

The 83,314 paragraphs have 5,729,727 WordPiece positions. The original memory stored 384 two-byte coordinates per position. For a fresh question, compare each normalized question vector with all those source vectors in its assigned novel. Integrate the attention-weighted similarity across a fixed interval of strengths. Average over the question using higher weights for rarer words. Each paragraph gets one response. The integral has a direct log-mean-exponential formula. No attention matrix for an entire book has to be stored by either system.

The new record stores the token sequence as compressed codes, paragraph lengths, a shared table for token types, and a short correction for each paragraph. A single token can have different contextual meanings. The correction recovers an approximation to their joint effect. Fit it at writing time on calibration directions. Use **no original document vectors** when scoring a real question. The packed record alone does not reproduce the original typography or every contextual distinction.

| Stored component | Bytes |
|---|---:|
| Original document V vectors | 4,400,430,336 |
| New codes, headers, lengths and fixed metadata | 8,027,930 |
| New variable-width correction coordinates | 8,889,536 |
| **New records across 16 editions** | **16,917,466** |
| Shared dictionary and transforms, charged once | 24,621,290 |
| **New retrieval representation** | **41,538,756** |

The per-book records averaged **2.953 bytes per position** and each fit its own three-byte rate. We tried the same writer settings on *Alice* and *Oz* at the widths affordable on each long source before looking at the new rankings. Ten volumes chose four bits per coordinate, four chose eight, two chose sixteen. [Selection](../results/shelves_pick.csv) · [Original projection sizes](../results/shelves_source.csv) · [Dictionary](../results/carriers_tables.csv)

The stored retrieval representation is **105.94 times smaller** using the source-vector comparison. Including the same 90,868,376-byte model file and 466,247-byte tokenizer on both sides changes the factor to **33.80**. Both need exact source text for quotations. Neither ratio includes it, the working arrays, location service or application. In this implementation a separate expanded table, transform and correction for each title would total 632.88 MB, plus 31.60 MB of native counts and postings. [Question assets](../results/stream_pilot_hardware.csv) · [Expanded arrays](../results/water_long_storage.csv)

There is an initial cost. The source encoder took 1,424 seconds total with other workloads present. Preparing, fitting and verifying the full set of alternatives took another 437 seconds. This is a research run of multiple choices. A fixed production writer would not have to repeat all of them. The program released the large working projection after checking its record and rankings, except for a preexisting pilot copy. Fresh reads were repeated from the records in [the search audit](WATER.md). [Writing work](../results/shelves_write.csv) · [Independent score check](../results/shelves_checks.csv)

## How much information transferred?

At each question, subtract the mean over the title's paragraphs. The relative error is the square root of total squared error divided by the square root of total centered reference energy. Retention is the average fraction of the original top eight paragraph addresses still in the top eight. All marked evidence is a different test, against the benchmark's locations. The last column charges the actual number of words in eight complete paragraphs.

| Reader | Centered error | Retention | Any at 3 | All at 8 | All at 32 | Words at 8 |
|---|---:|---:|---:|---:|---:|---:|
| Original value projections | 0.00% | 100.00% | 75.95% | 29.15% | 39.82% | 836 |
| Type table without correction | 65.65% | 57.39% | 74.27% | 27.73% | 39.69% | 691 |
| Maximum with correction | 20.68% | 65.13% | 69.30% | 25.92% | 36.13% | 832 |
| Fixed four-bit fit, learned multiplier | 13.17% | 79.65% | 74.40% | 28.96% | 39.88% | 834 |
| Fixed four-bit fit, unit multiplier | 14.44% | 81.00% | 74.40% | 28.64% | 39.37% | 831 |
| **Selected compact reader** | **13.68%** | **80.23%** | **74.53%** | **29.22%** | **39.43%** | **839** |
| Same record, table-only question | 30.97% | 63.00% | 77.05% | 28.77% | 39.75% | 1,008 |
| BM25 |  | 31.60% | 62.77% | 23.59% | 32.77% | 779 |
| BGE |  | 30.60% | 58.44% | 22.75% | 32.97% | 898 |
| Late interaction |  | 41.04% | 81.38% | 31.09% | 41.95% | 1,244 |
| Hybrid |  | 48.30% | 82.42% | 32.13% | 44.21% | 1,030 |
| Earlier trained reranker |  | 46.02% | **87.40%** | **35.36%** | **44.21%** | 1,184 |

Only 182 questions kept the exact same **set** of eight. Each of three sufficient gap tests certified zero unchanged full sets relative to the original function, despite 182 observed matches. Proving that we compute the compact function correctly and proving that it selects the same evidence as the contextual function are different problems.

The simple table for question words removed the query encoder, found a source at three on 81 more requests and lost it on 42. Complete evidence at eight gained 28 and lost 35. This is a possible way to spend less on new questions, with longer passages. It did **not** satisfy a one-point assurance on completion. The exploratory question-weighted difference was −0.45 points [−1.75, +0.84] with four comparisons. [Question alternatives](../results/shelves_static.csv)

## Is a one-point tolerance supported?

Using 20,000 paired draws and adjusting for ten predeclared comparisons, question-weighted relative error was **13.68% [13.42, 13.95]**. Its upper limit was comfortably below 20%. Retention was **80.23% [79.35, 81.12]**, reaching 80% in the point estimate only. Completion relative to the original changed by **+0.06 points [−0.84, +1.03]**. The predeclared lower limit was −1.00 point. The equal-label estimate was +0.02 [−0.97, +1.11]. These analyses pass the completion tolerance narrowly. The trained reranker still led by 6.14 points [4.07, 8.27] in the question-weighted comparison.

**A dependency matters.** The 16 labels include two editions of the same story. A source released under the name *Billy Budd* actually matched paragraphs from *Moby-Dick*. As in the original [alignment audit](../results/volume_editions.csv), the 16-label test counted both. After the first result we repeated the planned calculations grouping those two labels, omitting the disputed one, and restricting to fully aligned questions in the other fifteen. [Sensitivity tables](../results/shelves_sensitivity.csv) · [Code](../experiments/shelves_sensitivity.py)

| Unit of resampling | Questions | Change in complete evidence at 8 | Adjusted interval in points |
|---|---:|---:|---:|
| Each of the 16 labels | 1,547 | +0.02 | −0.97 to +1.11 |
| Each of 15 works, duplicate editions together | 1,547 | −0.14 | −1.06 to +0.81 |
| Each of 15 labels, disputed edition removed | 1,484 | −0.19 | −1.08 to +0.72 |
| Same 15, with all locations aligned | 1,455 | −0.18 | −1.07 to +0.75 |

We cannot claim robust preservation within one point on new works. Including the original four titles would be an even less demanding confirmation because they informed the writer. On the 1,469 strict requests in the larger test the compact reader found all evidence in 30.22% versus 30.16% for the original and 36.56% for the trained reranker. The primary panel retains every miss, including the 34 questions with no complete alignment.

**What to take forward.** The memory scales to large books for a specified response, and the search can certify many shortcuts. Choosing the right response is still the bottleneck. A [new comparison](../VERTICES.md) starts from the trained late-interaction model. The intended gain is lower cost at comparable evidence, especially when pieces of an answer appear in different places.
