# Can we forget which words were paired and still bound the answer?

[Original question](../HOLLY.md) · [Second test](../HOLLY-UPPER.md) · [Proof and counterexamples](../THEORY.md#1046-a-coarsest-pairing-that-is-worst-for-every-visible-set) · [First enumeration](../results/holly_exhaustive.csv) · [Refined enumeration](../results/holly_upper.csv)

**Yes, for how much probability a reader assigns to showing one hidden quotation.** Keep the first-word distribution and the last-word distribution inside each pair of cells. Delete the pairing. For every display, matching the first words in order to the last words in order gives exactly the smallest possible mass of complete quotations. The same matching works for *all* displays, even multiple separated excerpts on three screens.

For the other extreme the length limit matters. If each cell contains at most as many words as the longest legal quotation, a second pairing gives **all maxima at once**. For a cell paired with itself, process ends from left to right and use the most recent available start. Across two different cells, first subtract the maximum allowed distance from the end positions, then use the same construction in the opposite role. The argument applies [directed transport](https://www.math.uwaterloo.ca/~wang/papers/2021Nutz-Wang-AAP.pdf#page=8) to the two support restrictions. A common upper assignment can fail with just four words in a larger cell.

## Exhaustive verification

For one to five words, every possible maximum length and zero through four units of mass, enumerate all 12,139 legal joint tables. Group identical stored records **separately** for each passage length, maximum length and cell size. Try all subsets of the words, including the empty display, all noncontiguous displays and every possible run. Check the original tables, the reconstructed marginal records and witness pairings. Each level checked 344,138 full-table and display pairs.

| Words per cell | Different records | Record and display pairs | True lower and upper differ | Initial upper too high | Refined upper too high | Records without a common maximizing table |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 9,051 | 252,138 | 10,788 | 51,395 | 11 | 88 |
| 4 | 10,421 | 295,978 | 5,983 | 23,705 | 0 | 21 |
| 2 | 11,817 | 334,890 | 573 | 237 | 0 | 0 |
| 1 | 12,139 | 344,138 | 0 | 0 | 0 | 0 |

The lower estimate was exact throughout. For cells no longer than the permitted quotation, both bounds and their common witnesses were exact on **961,932** record and display pairs over four levels. The earlier upper missed 28,975 of those. In the 265,212 cases outside that condition, there were 11 remaining overestimates, all with five words and maximum length four. Having an exact upper for each display separately still leaves the possibility of mutually incompatible maximizers. The enumeration counts repeated tests of the same legal distributions across levels. These are deterministic checks, with no sampling confidence interval.

## What changed during testing?

The first implementation added the initial maxima of separate runs. That can double count, exceeding total passage mass in 82 cases at the coarsest level. We capped the sum at the known total. The 51,395 loose estimates in the table are **after** the cap. The refined calculation used the same cap. An initial accounting assertion assumed every tightened estimate became exact. Four estimates tightened and remained loose. The final accounting explicitly measures that overlap. Both calculations were re-executed with their corrected checks.

This result reduces the information needed for a **decision guarantee**. The compatible distributions can still give very different scores, and the original forecast can assign little mass to the right quotation. No book quality, measured time advantage or improvement over a direct program follows from these small checks. The cost of writing the record and of computing any unresolved entries still matters.
