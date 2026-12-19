# Can we keep the possible quotations in two bits per word?

[Question fixed in advance](../PUNCT.md) · [Derivation](../THEORY.md#823-enumerating-all-quotations-belonging-to-one-region) · [Size and time](../results/punct_summary.csv) · [Check each book](../results/punct_reconstruction.csv)

**Yes, for their positions.** With the original text, its word offsets and the passage boundaries already present, the reader only needs to know what sort of break follows a word. It can regenerate every legal pair of endpoints of length up to 224 when asked. Keeping extra counts makes this practical. On 60 books the total for this component is 2.22 MB, including the counts, versus 314.41 MB. The complete searchable index shrank by **2.15×**.

## What changes in the reader?

Suppose a reader wants a quotation near word 7. A legal phrase can start earlier if its midpoint lands in the requested region. We compute the range of possible starts, then the exact range of possible ends for each start. The sorted cuts give the original order, including ties. Even a region with no usable punctuation has the same fallback. The [native code](../native/punct.cpp) also skips empty runs by checking 64 positions at once. The [reader](../src/punct.py) asks for selected regions, individual boundary classes and internal punctuation counts as before.

Two bits select no separator, comma, intermediate break or sentence end. Passage boundaries take precedence and are recovered from the shared passage offsets. Two 32-bit prefix counts every 256 positions add about a quarter bit per coordinate. The stored codes cover the initial coordinate as well as each word ending. Neither vocabulary nor meaning can be recovered from these codes.

## The same 60 books and 1,800 requests

| Data retained for the quotation step | Component, MB | Complete index, MB | Build, s | Requested lookups, s |
|---|---:|---:|---:|---:|
| Every candidate with counters | 314.41 | 582.86 | 4.718 | 0.0498 |
| One class byte and two counts per coordinate | 71.02 | 339.47 | 0.0796 | 0.0464 |
| Two bit planes plus counts every 256 positions | **2.22** | **270.67** | **0.0674** | 0.0973 |

MB means one million bytes. The other 268.45 MB for source, offsets, dictionary and contextual vectors stay in all three totals. These are payload sizes, excluding shared networks, allocator overhead, temporary arrays and runtime memory. The factor of 141.62 applies to one component. Dropping the list alone gives 4.43× for that component. Building the new versions also uses a faster native punctuation extractor. The timing difference combines those changes.

A separate at-rest estimate uses zlib level 6 on each book's arrays. It gives 64.04, 4.97 and 1.13 MB respectively for this component, with counts rebuilt for the packed version. This is a different comparison from random-access storage. The [public archive](../output/punct-codes.npz) covers all 100 books and includes lengths and offsets.

## What was checked?

- On all 100 books the 12,083,122 words give **45,422,994** candidate intervals across 144,100 regions. The compact library exactly reproduced every ordered list, punctuation class, count, grouping and endpoint. The evaluation portion contains 30,376,621 intervals.
- We replayed [the live two-round reader](SPARSE-LIVE.md)'s 276 groups of requests. They touch 7,461 regions with repeats and regenerate 2,316,533 intervals. Each lookup includes endpoint classes and counts. We rotated the order of the three methods and summed the median of three runs per book on one CPU thread. The recorded extra cost over retaining all candidates was **47.5 ms across the entire workload**. GPU collection ran on the same machine. The difference is descriptive.
- We also used the observed request groups for the selected word-product reader and the earlier shared replies. For 7,178 regions and 2,252,708 candidate phrases all **93,878,336** numeric entries of the phrase features matched exactly. Many entries belong to the same request.
- The [public check](../experiments/punct_report.py) derives pairs independently from their final endpoints, then checks the digests of the earlier arrays, the native reconstruction and the lookup schedule. It requires no text. Verifying the original punctuation and the feature extraction from words separately requires the source.

This saves space and work before a new question. It does not by itself cut the time for reading a prepared book in half. The next live test must charge reconstruction wherever a model asks for it.
