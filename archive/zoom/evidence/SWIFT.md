# Can we afford to start a new book?

**The static index made opening the collection much faster. It also missed enough evidence to fail the chosen quality test.** On the same book requests, a system reviewing 64 candidates cost 291.53 seconds including preparation. The contextual system reviewing 96 cost 3,219.27. Complete evidence fell from 43.17% to 40.08%.

[Plan](../SWIFT.md) · [Service contract](../SWIFT-LIVE.md) · [Selection and prices](../results/swift_live_test.csv) · [Paired uncertainty](../results/swift_live_test_diff.csv)

## What is paid once?

A static writer can assemble representations from a fixed vocabulary and a passage's word positions without passing its text through the contextual encoder. Both alternatives store the source separately. Both nominate 512 passages for each request. Up to 96 can be purchased for a second, contextual reading. Scores of unevaluated passages are still eligible for display. Comparing two tariffs for the same index would miss the dominant cost of writing a new collection.

Use the supplied title, request one 1,024-word display and grade the locations of all marked paragraphs. We charged **1,953 requests over 20 books**. Scores average within each book and then across the 19 eligible books. There were 1,861 gradeable requests. The [eligibility correction](../CLARIFICATIONS.md) explains the 63 requests from the overlapping edition, 29 with an unlocated source, and three retained with more than one valid location. Partial coverage is the mean fraction of required sources present. The hard one-point floors apply to both completion and partial coverage.

| Initial representation and second read | Complete | Partial | Write s | Ready s | Total s |
|---|---:|---:|---:|---:|---:|
| Static direct, none | 36.14% | 60.69% | 31.28 | 2.65 | 33.92 |
| Static pairs, none | 36.17% | 60.81% | 33.24 | 3.25 | 36.48 |
| Static pairs, 48 | 39.32% | 64.70% | 43.17 | 191.12 | 234.29 |
| Static direct, 64 | 39.88% | 65.16% | 41.21 | 252.10 | 293.31 |
| Static pairs, 64 | **40.08%** | **65.32%** | 43.17 | 248.36 | 291.53 |
| Contextual, quarter allowance | 42.36% | 67.32% | 2,689.92 | 260.27 | 2,950.19 |
| Contextual, 96 small | 43.17% | 67.96% | 2,689.92 | 529.35 | 3,219.27 |
| Contextual, 32 large | 42.83% | 67.66% | 2,689.92 | 2,369.11 | 5,059.03 |

The selected 64-review combination was 17.35× [14.95, 20.53] faster than the large reference including setup and 9.54× [9.25, 9.81] with the index ready. Completion fell **2.74 points** [−4.65, −0.86] and coverage fell **2.35** [−3.96, −0.94]. Against the 96-review small model, the time ratios were 11.04× and 2.13×. The complete-evidence difference was −3.08 points [−4.98, −1.05]. Against the direct static system at equal depth the pair feature gained 0.20 points [−0.90, +1.15]. These are the adjusted intervals. The cheaper 48-review selection lost still more quality. The speed and quality goals were simultaneous.

Only 2.10% of the 480 four-source requests had every source in the selected display, averaged over titles. That is a much stronger limitation than the mean might suggest. Comparing live to archived processing, the first-stage lists were identical for the chosen reader. The [output audit](../results/swift_live_test_audit.csv) recorded 42 single-view selections that differed, and 101 requests with some nested difference. The table grades live answers.

## Identify what cannot be repaired by ranking

For a fixed proposal list, give the selector the correct addresses. Map each passage to the bit mask of annotated sources that it contains. The minimum cumulative word count for each possible union of masks is obtained by either adding the next passage or skipping it. An all-source mask costing at most 1,024 words proves feasibility. Missing references are impossible to recover without changing the list.

The [separate ceiling check](../results/swift_ceiling.csv) evaluated the archived rankings. At depth 512 the static index could conceivably complete 77.33% of questions. For 20.66% at least one source was absent, and for another 2.01% the complete combination could not fit. For 37.19% the sources would fit but the selector did not show them. The corresponding contextual ceiling was 81.78%. A more accurate selector has room to improve, but even a perfect one would not eliminate the cost of the missing candidate.

These are subsequent experiments on an already studied collection. See [position features](COINCIDENCE.md), [what happens on other retrieval tasks](NANOBEIR.md) and [the adaptive book service](RACE.md).
