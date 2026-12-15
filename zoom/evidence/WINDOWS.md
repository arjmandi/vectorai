# Can we reuse the same question at every possible width?

**The calculation can be exact and useful for repeated lookups. Its objective can still be wrong for the reader.** We compiled an ordered term matcher for arbitrary windows of a book. On 152 questions and 16,384 long windows per question it matched the direct calculations and ran 3.06 times as fast, including preparation. At 1,000 long windows or at 16,384 short ones the strongest direct method was cheaper. For finding the actual paragraphs required to answer novel questions, the [learned passage reader](SCROLL.md) has a large advantage over either exact match implementation.

[Idea](../SUBVIEW-WINDOWS.md) · [Frozen workload](../SUBVIEW-WINDOWS-FIT.md) · [Input correction](../SUBVIEW-WINDOWS-INPUTS.md) · [Proofs, §§257–260](../THEORY.md#257-one-address-per-source-token-describes-every-contiguous-ordered-match)

## What is compiled?

The book stays on disk with each paragraph boundary and word position. Each new question selects a subset of columns through posting lists for the words. A short sequence of numbers changes when a word from the question occurs. It describes the score of every **contiguous** excerpt under longest common subsequence matching. Duplicate occurrences matter. Different punctuations at the exterior of a word are removed. A second question condition excludes a fixed list of common words. The score ignores syntax and equivalence of meaning. A word the author never wrote earns no credit.

The calculation uses [semi-local string comparison](https://arxiv.org/abs/0707.3619). A history event records an active source address and its predecessor. If an event sequence links several words together, an interval earns one point for including any member of that chain. The [exact implementation](../src/window_flow.py) can count this using a snapshot of the last members and a short sequence of later changes. For an alternative index, a wavelet matrix counts qualifying events by prefix and address. The direct [bit-parallel implementation](../native/window_direct.cpp) can instead walk the visible source symbols. We also tested a compiled sparse direct version that skips words absent from the query.

**Why the score can be reused.** For a fixed right boundary, the ordered match length for any left boundary equals the count of surviving addresses to its right. Keeping a snapshot every 16 active columns trades space for the cost of replaying at most 15 changes. Decreasing the interval between snapshots changes the cost and leaves the score identical. None of these indexes replaces the text. Concatenating separated quotations can change the matching order. The [quotation test](QUOTES.md) treats this problem explicitly.

## Timing a changed view

All implementations receive the same integer vocabulary, source and query terms. We timed question-specific construction and every lookup batch separately. We allocated book writing over the number of questions timed per source. Preparation of the shared word IDs, sampling ranges, neural inference and displaying the answer are outside these measurements. The main workload combines 72 questions on *Alice* and *Oz* and four questions on each of 20 complete labels. The 16 reader presets are supplementary. Ranges were drawn independently of evidence. The two measured orders were reversed to reduce order effects.

| Different ranges per known question | Longer, 512 to 8,192 words | Shorter, 32 to 512 words |
|---:|---:|---:|
| 1 | 0.028× | 0.027× |
| 100 | 0.191× | 0.042× |
| 1,000 | 0.768× | 0.139× |
| 10,000 | 2.303× | 0.677× |
| 16,384 | **3.062×** | **0.890×** |

Each ratio divides the fastest direct total chosen separately for each question by the total for a snapshot every 16 active columns. A ratio above one favors the compiled index. At the longest batch the 95% paired book interval is 2.289 to 3.970 for long ranges and 0.712 to 1.090 for short ones. The long-range result is 6.57× for the 72 demonstration questions alone and 2.40× for the other 80. The first interval has just two independent demonstration books. The main timings resample the 22 input book labels. Overlapping editions and nonrandom question selection limit any interpretation as a population interval.

| Method at 16,384 long ranges | Book preparation | Per-question setup, summed | Lookups | Total | Mean retained per question |
|---|---:|---:|---:|---:|---:|
| Direct, on demand | 8.51 ms | 2.74 ms | 12,262.34 ms | 12,273.59 ms | 68 kB |
| Direct, dense | 0 | 256.36 ms | 13,229.54 ms | 13,485.90 ms | 557 kB |
| Direct, sparse | 0 | 289.95 ms | 1,664.10 ms | 1,954.05 ms | 217 kB |
| Wavelet rank index | 94.48 ms | 458.43 ms | 624.75 ms | 1,177.66 ms | 134 kB |
| Snapshot every active word | 94.48 ms | 377.45 ms | 174.71 ms | 646.64 ms | 1,610 kB |
| **Snapshot every 16** | 94.48 ms | 357.18 ms | 186.50 ms | **638.16 ms** | 236 kB |
| Snapshot every 64 | 94.48 ms | 353.62 ms | 197.93 ms | 646.03 ms | 167 kB |
| Snapshot every 256 | 94.48 ms | 352.27 ms | 215.55 ms | 662.30 ms | 150 kB |

The comparison to another compiled scheme matters. With all book and request costs included the ratio against the wavelet rank index is 1.85 [1.67, 2.05] and against snapshots at every word 1.01 [0.96, 1.06]. Retained bytes describe each method's auxiliary data. Raw source, postings, intermediate event vectors, output masks and peak process size are separate. On already-compiled long requests, the warm ratio against sparse direct scoring is 8.92 [8.56, 9.35]. Precomputing on behalf of unknown questions would incur costs before anyone had used the answer.

[Full table](../results/window_cost_books.csv) · [Paired ratios](../results/window_diff_books.csv) · [Timing protocol in code](../experiments/window_lookup.py) · [Per-source setup](../results/window_books_books.csv)

## Can every width be optimal simultaneously?

Suppose a reader can add one word to either end of the current excerpt and never remove a word. We compute the smallest possible worst deficit relative to choosing a new unrestricted excerpt at every width. Only the widths where the best match increases need a constraint. For a fixed allowed loss, track the intervals of starts still reachable at those critical widths. Expand by the increase in width and intersect with the starts which earn enough at the next level. If nothing survives, that loss is impossible. A surviving sequence can be interpolated exactly by adjoining words between critical widths.

| Request condition | Questions | Optimal at every width | Mean worst loss | Greatest worst loss | Center on a full-score window | Total seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full books, all terms | 1,953 | 29 | 2.09 | 4 | 6.24 | 29.39 |
| Full books, content terms | 1,953 | 78 | 1.39 | 3 | 4.74 | 2.43 |
| Demonstrations, all terms | 72 | 1 | 1.18 | 2 | 3.85 | 0.072 |
| Demonstrations, content terms | 72 | 21 | 0.72 | 2 | 2.29 | 0.011 |

A match of all available terms can occur even if the answer is absent. The center control uses the midpoint of the earliest shortest window giving the full available score. All 451,660,639 width requests, including width zero per question, are covered by the [full-book calculation](../results/window_frontier_books.csv). There are 451,658,686 positive widths counting each question's book length. The 36,148 knots of the all-term trace occupy 289,184 bytes. Proof data, index, input book, model parameters and metadata are additional. That compact list is a way to reconstruct chosen **positions**. It cannot reconstruct missing text. Filtering unnecessary events reduced the planning time from 26.38 to 22.69 seconds. Including writing and compilation, the ratio was 1.13 [1.12, 1.13]. Content filtering itself changes the objective and cannot be counted as speeding up the original one.

## Pushing resolution

We repeated the exact planner at **1,048,576 positions**. A reverse request on an eight-symbol cycle had every source word active. It needed 34 knots and no regret across all widths in 286 ms. On a random 65,536-symbol source only 544 columns were active, 28 terms of 32 could match and the best nested solution lost as many as three. Its complete preparation took 109 ms, of which just 0.39 ms was the filtered solver. Repeated *Alice* with a natural question required seven knots, lost at most one term and took 22 ms. With only absent terms two knots suffice and every window scores zero.

At this scale the unrestricted direct on-demand implementation took 83.58 ms on 16,384 long ranges in the dense cycle and the snapshot index took 127.62 ms. A very sparse random input also favored direct scoring once the posting list construction was charged. On repeated *Alice* the same index took 10.99 ms versus 15.47 for the direct sparse comparator. Scale alone does not determine the winner. The number of queries per written source, the match density and how many views reuse the same query all matter.

[All widths at scale](../results/window_frontier_scale.csv) · [Time and memory by method](../results/window_cost_scale.csv) · [Checks of the chain construction](../tests/test_window_chain.py) · [Comparison with actual evidence](SCROLL.md)
