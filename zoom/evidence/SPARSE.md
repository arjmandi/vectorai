# Which words have to be close together?

[Question and controls](../SPARSE.md) · [Proof of the smaller search](../THEORY.md#813-products-of-distinct-clues-have-sparse-maxima) · [Ranking scores](../results/sparse_retrieval.csv) · [Gains and losses](../results/sparse_differences.csv) · [Candidate coverage](../results/sparse_coverage.csv) · [Cost of reading the candidates](SPARSE-VIEWS.md)

**Position helped. Combining every subset of nearby terms added no clear advantage.** The new law retrieved the supporting phrase in the first passage on 1,036 of the 1,800 evaluation questions. A direct count of distinct words within a given distance succeeded 1,039 times. The more elaborate method gained 34 cases and lost 37, a difference of −0.17 percentage points, with a paired 95% interval of −1.11 to +0.83. These methods receive identical positions and rarity weights.

## One book and one query at a time

A question may mention a person, a room and a letter. If each appears somewhere in a 400-word passage, the passage can rank highly even if the person never saw the letter. For each proposed word location, determine the distance to the nearest occurrence of each clue in the passage. The product uses all interactions between the distinct clues. The competing box score counts a clue once if it is near enough. Each law uses three distances, 12, 40 and 120 words. The earlier pair law can also use matches across passage boundaries and uses different distances and weights. Its comparison changes multiple things at once.

Each combined method starts with BM25 at the original passage and smaller region scales. All retain precisely the same number of candidate locations. A highest-ranked passage is a success only if it contains the entire required string after lowercasing. The column at 20 counts a question once if any one of twenty passages contains the whole string. The generator's original passage can sometimes be found even when the phrase is absent. We keep all 299 questions without an exact match in the denominator of 1,800.

| Search method | First passage | First 20 | Original passage first |
|---|---:|---:|---:|
| Passage BM25 | 1,004 | 1,416 | 1,220 |
| Both BM25 scales | 1,006 | 1,423 | 1,219 |
| Add box | 1,039 | 1,422 | 1,259 |
| Add product | 1,036 | 1,423 | 1,260 |
| Add both position laws | 1,026 | 1,417 | 1,245 |
| Add earlier pair law | **1,056** | **1,430** | **1,281** |
| BGE alone on original passages | 712 | 1,327 | 860 |
| BM25 and BGE at both scales | 1,067 | 1,461 | 1,280 |
| Add pair law to both scales and encoders | 1,125 | 1,463 | 1,355 |
| [Earlier full neural combination](GUTEN-RETRIEVAL.md) | 1,215 | 1,463 | 1,472 |

Against BM25 at both scales the product improved first-passage recall by 1.67 points [+0.11, +3.28]. The box gained 1.83 [+0.61, +3.17], and the earlier pair gained 2.78 [+1.56, +4.11]. Adding contextual embeddings to that pair system was helpful despite the weak result for BGE alone. Without them, the pair method gained 76 but lost 145 first passages, a net loss of 3.83 points [1.94, 5.67]. These are descriptive book-level percentile intervals from 10,000 paired resamples on the same 60 books. They do not account for searching many alternatives.

On the full 3,000-question collection the product and box exchanged places, at 1,732 and 1,729 first hits. Their difference is again three questions. The earlier pair combination reached 1,749. Choosing the split after seeing the results could reverse a claim based on this small difference.

## What the smaller search actually saved

The smooth law is convex between successive clue positions. Checking the endpoints of these intervals and the edges of a region suffices to find its maximum. The box is constant between changes in which clues are covered. We verified all six scores and peak positions in all 4,323,000 question and region pairs against a scan of every word. That is **25,938,000** matched numerical and position comparisons across 100 books. The combined solver took 0.988 seconds compared with 11.979 for the word scan, about 12.1× for this operation. The product required 11,034,215 of 362,493,660 possible word positions. Each of the box computations used between 7.35 and 8.92 million positions.

The [cost table](../results/sparse_lists.csv) separates the [native maxima](../native/sparse.cpp) from constructing the dictionary, scoring BM25, ranking passages and choosing locations. Order of the two scans was balanced across books. Work on this component is already small. Buying a neural reading for a poorly chosen location remains expensive.

Of 1,501 evaluation requests with a literal occurrence, the pair system retained at least one correct passage for 1,430 and at least one region containing the supporting phrase's midpoint for 1,368. The product retained 1,423 and 1,350 respectively. A long view can extend beyond its candidate, so these counts describe the search and give no absolute bound on the final delivery. Read the [complete display test](SPARSE-VIEWS.md) for what reached the reader.
