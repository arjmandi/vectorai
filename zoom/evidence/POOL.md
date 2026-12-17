# Can we read the book just once?

[Design](../POOL.md) · [Equation](../THEORY.md#825-a-primitive-for-the-contextualized-book) · [Writer by book](../results/pool_write.csv) · [All ranks](../results/pool_retrieval.csv) · [Paired changes](../results/pool_differences.csv) · [Coverage](../results/pool_coverage.csv)

**One pass with Bekko kept the first result competitive.** With the same lexical search and position field, it found a complete quotation in the first passage on 1,132 questions. Encoding both levels separately with Bekko gave 1,131. The original BGE combination obtained 1,125. The small differences between those three are within sampling uncertainty. None matched the earlier 1,215 first hits using several additional neural readers after search.

## What is stored?

Given the words of a passage, the contextual model computes vectors that already depend on the surrounding words. Define the slope over each word as the sum of its token vectors. The integral of those slopes between two addresses gives a vector for the text between them. The program performs this integration directly while those vectors are available. It keeps two scales of normalized directions, one per original passage and one per region. A new question needs its own direction, then just dot products with the stored directions for this part of retrieval. The [construction and its counterexamples](../THEORY.md#825-a-primitive-for-the-contextualized-book) distinguish selecting a stored scale from recovering a missing one.

We tested the [late chunking idea](https://arxiv.org/abs/2409.04701) with overlapping word ranges and two encoders. A second one-pass approach computes each region independently, then averages those directions with weights equal to the lengths of their disjoint cores. The expensive control encodes every passage and region separately. None of the three requires a question when encoding the book. [Implementation details](../POOL.md#representation) include special tokens, assignment of token pieces to words and handling of overlength passages.

## Preparation and search on the same 60 books

| Model and method | Model input tokens | Seconds for vectors | Hits at 1 | At 5 | At 20 |
|---|---:|---:|---:|---:|---:|
| BGE micro, both passes | 23,544,874 | 153.76 | 1,073 | 1,378 | 1,452 |
| BGE micro, passage first | 10,594,517 | 80.60 | 1,034 | 1,362 | 1,446 |
| BGE micro, regions first | 12,950,357 | 79.52 | 1,079 | 1,373 | 1,454 |
| Bekko, both passes | 22,852,605 | 175.37 | 1,131 | 1,393 | 1,467 |
| **Bekko, passage first** | **10,272,540** | **90.06** | **1,132** | **1,394** | **1,467** |
| Bekko, regions first | 12,580,065 | 91.40 | 1,111 | 1,385 | 1,461 |
| Original BGE search | 23,544,874 | See below | 1,125 | 1,385 | 1,463 |
| BM25 on passages | 0 | Separate index | 1,004 | 1,313 | 1,416 |

Every cell counts at most one hit per question out of 1,800. The test requires the whole marked phrase in one original passage, ignoring case. On 299 questions no such passage exists. We kept these in the denominator. The 1,467 hits at twenty with Bekko recover 97.7% of the 1,501 possible matches. Searching for the original source passage instead gives 1,367 at one and 1,760 at twenty. Only 714 first-choice regions contain a possible midpoint of the phrase. At 32 regions this rises to 1,415. Locating the right few words is a separate task.

**The position field contributes most at the first result.** Adding it to the four ordinary ranks for passage-first Bekko corrected 78 misses and introduced 38, or +2.22 percentage points [1.11, 3.39]. At five the advantage was +0.39 [−0.11, 0.94]. At twenty the same +0.39 came from eight gains and one loss. This signal is the [analytic nearest-term field](GUTEN-RETRIEVAL.md#how-we-read-a-book). The contextual AI supplies the other directions. The added signal has no image rendering step.

**Scale construction depends on the encoder.** Compared with two Bekko passes, the passage-first version gained 35 and lost 34 at one, +0.06 points [−0.95, 1.11]. With BGE micro the same change gave −2.17 [−3.56, −0.83]. The regions-first version gave −1.11 [−2.11, −0.11] with Bekko and +0.33 [−0.83, 1.39] with BGE micro. The passage-first Bekko comparison against original BGE gave +0.39 [−1.11, 1.94]. These are paired 95% percentile intervals over 10,000 resamples of the books, seed 201237. Multiple contrasts on this familiar test set are descriptive. A small observed difference does not establish equivalence.

## What did we pay for?

For each encoder the collection ran two passes, alternating the order. The table charges only the operations needed by the specified construction, using measured component times. The independent two-pass cost retains the work of locating word offsets but leaves out the extra pooling of local token states. The one-pass passage timings include this pooling, 6.19 and 5.90 seconds. Regions-first includes gathering the excerpts and constructing the parent directions. Parsing, preparing the lexical index, saving and reading the query are separate. The original BGE ranks used the earlier CPU vectors. [Rewriting them on the GPU](SPARSE-WRITE.md) took 466.48 seconds including layout and changed some rankings. A [fresh comparison](../POOL-LIVE.md) must include both writing and request time.

Every alternative keeps exactly 118,687 directions with 384 half-precision coordinates, or 91,151,616 bytes per collection of 60 books. The model weights, word positions and lexical index are separate. The writers made 7,687 and 45 extra passage blocks respectively. No region needed a split. The [seven-string verification](../results/pool_parity.csv) compared both models to CPU PyTorch. The largest observed cosine distance of either mean or region direction was below 0.0000008. This limited check leaves open numerical differences on other inputs.

For the next-stage experiment, the six lists of 32 regions overlapped. Storing one observation per identical question and region reduced 576,000 requests across all 100 books to [148,105 distinct pairs](../results/pool_capture.csv) and 23,169,846 input tokens. This saving belongs to the research process. Each single deployed method pays for all of its own requests.
