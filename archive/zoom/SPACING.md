# Distinct evidence for a fixed number of windows

Eight top locations often overlap. This follow-up compares the eight strongest five-sentence passages with the eight highest-scoring **disjoint** five-sentence passages. All alignments have complete windows, centered on a genuine sentence. Absolute coordinates include the first two and last two sentences of each novel. Consecutive legal centers in different books therefore never collide. The score is exactly the same nonnegative field on the sentences. The objective here is the sum of the eight center scores. It does not have access to the target quote.

## Scientific claim

Each chosen center blocks at most nine positions. After removing one member from an optimum, its seven companions together can block at most 63. Consequently there is an optimal answer contained in the 64 highest-scoring positions over the whole library, with a deterministic preference for earlier addresses on score ties. A stronger early stopping rule is available. If D(j) is the highest total over j compatible centers already exposed and s bounds every unseen score, compare the current D(8) with every D(j) + (8 − j)s for j below eight. A strict win suffices. Apply the previous event argument to legal centers, treating each book's first and last legal center as additional seeds.

## Tests

Use the identical 10,000 training-side stress questions and 51 books as the [index comparison](INDEXED.md). No selection on the seven evaluation titles. Compare overlapping results, greedy spacing, a full optimal scan, its strongest 64-position reduction, a direct sparse algorithm and the adaptive certificate. Check the DP against exhaustive small cases, including zero scores and ties. Count setup, calls, positions exposed, interval overlap, complete quotation coverage and ordered agreement. Measure computation on the same calls, with fresh text preprocessing. No unseen relevance claim for this panel. Test a separate sparse scale and dense worst case if the reduction is material.
