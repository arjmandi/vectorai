# Find the same peaks without drawing the whole grid

**The numerical shortcut worked on every book.** Across 100 books and 3,000 questions it visited 3.04% of the word positions and returned the same peak scores and locations in all 4,323,000 comparisons. The search alone ran 21.10× as fast as visiting every word. Including the time to prepare the book and its search terms reduced the ratio to **1.30×** at 30 requests per book.

[Plan](../GUTEN-FIELD.md) · [Proof](../THEORY.md#760-a-location-field-on-the-words-of-a-book) · [Source checks](../GUTEN-READ.md) · [Rebuild](../REPRODUCE.md#il-compare-resolutions-on-100-books) · [Summary](../results/guten_sampling.csv)

## Why the peak is enough here

Think of a question naming two characters and a place. Starting from each matching word, propagate a signal in both directions. Its strength decays with distance. Each clue contributes at most once at any point in the book. Reward locations where different clues arrive together. The score rises near some of their meetings. The strongest location can still be the wrong meeting.

The differential equation has a direct solution. The largest score within a part occurs at one of its two end words or a word matching a clue. Between two successive such points the score is convex, so any internal maximum can also be found at an endpoint. This fact lets us adapt resolution to the question. It depends on the specific nonnegative interactions in this model. A learned model with unrestricted negative interactions need not have this property. No visual generator is required here.

## How many positions did it take?

| Positions checked in each part | Samples | Changed peak locations | Changed winning passages | Search seconds |
|---|---:|---:|---:|---:|
| Both ends, up to 96 words apart | 8,645,940 | 1,314,382 | 1,083 | 0.215 |
| Every 16 words and both ends | 28,607,580 | 1,242,187 | 357 | 0.526 |
| Every four words and both ends | 95,504,700 | 993,476 | 102 | 1.495 |
| **Both ends and matching words** | **11,034,215** | **0** | **0** | **0.255** |
| Every word | 362,493,660 | 0 | 0 | 5.374 |

The denominator for locations is 4,323,000 parts across requests. For winning passages it is 3,000 questions. A four-word grid missed the correct numerical score on 993,472 parts. Four more had the same score at a different location. On the full comparison the sparse rule also returned identical scores and locations for the simpler field with no pair interactions. The 96-word grid is faster still, but disagrees on the leading passage for 36.1% of requests.

## Time to use the result

- Splitting the words and building the term lists took 16.451 seconds. The payload estimate for positions, stem keys, one pointer per list, running lengths and part boundaries is 103,498,252 bytes, excluding Python objects and the original source. Preparing all 3,000 lists of active clues took 0.403 seconds. All questions had at least one such clue.
- Once the books were prepared, combining the preparation of requests with the search cost 0.657 seconds versus 5.777 seconds, an **8.79×** advantage. At the observed workload the corresponding totals including the books were 17.108 and 22.228 seconds. Linear extrapolation at the same query mix would put a twofold advantage over this grid at about 111 requests per book. No larger workload was timed here.
- The measured BM25 controls on passages **and** neighborhoods together cost 1.851 seconds on the same term index. They compute different rankings. These clocks end before final passage sorting, neural scoring, answer verification or display. They cannot establish a full service speedup.
- Physical times are sums across books, on one CPU thread with other studies running. For the searches take the median sum over three rounds in shuffled order after a warmup. The sparse sums ranged from 0.254 to 0.255 seconds. The full ones ranged from 5.362 to 5.536. The sparse median was faster in each of 100 books. The search includes validating addresses, allocating the output and reporting two scores and two word positions per part. The other costs are single measurements.

[Per-book inputs](../results/guten_data.csv) · [Term work](../results/guten_field.csv) · [Each timing](../results/guten_clock.csv) · [Recount](../experiments/guten_sampling.py) · [Solver](../native/guten.cpp)

**These comparisons did not use any answer, generating passage or evidence label.** A correct solution of the field can still point to the wrong text. [The separate retrieval and quotation task](../GUTEN.md) uses the marked phrase itself.
