# Can we measure exactly what changes without locating the quotation?

[Observed failure of uniform grids](results/anemone_summary.csv) · [Admissible sets](THEORY.md#926-when-the-number-of-occurrences-is-unknown) · [Fixed screens](evidence/AZALEA.md)

This is a theory and measurement follow-up after the coarse-grid results. Even with perfect containment answers on every two-word cell interval, the difference between the protected reader and the three direct leaders remains ambiguous on 155 of 1,800 questions when occurrence counts are unavailable. An active measurement could target the portions that can **affect a conclusion**.

## The exact target

Fix the two readers' actual physical screens at 48, 112 and 224 words. Recover the three signed hit differences in order. Never require either reader's individual hits when the contrast is already known. An ideal query returns a bit for one contiguous interval in one physical passage, whether that interval contains any complete occurrence. Permit any number of occurrences, including zero and copies in separate passages. The hidden word sequence and occurrence coordinates cannot be used for choosing probes. Only the exact bit oracle can access them. All results are exploratory measurements of this narrower task. A learned model would have to be evaluated against the oracle and its ink, writing, verification and read costs paid.

## Claims to test before using the data

1. A fixed nonadaptive measurement which must work on every admissible occurrence set needs precisely the distinct physical runs of unequal pairs of screens. Even a run common to two nonidentical screens can matter. No larger interval can take the place of a necessary run in every possible world.
2. After an arbitrary transcript, report each screen as true, false or a set of still possible runs. A comparison is settled if both screens are fixed or both have the same residual set. Check the criterion against all possible joint patterns. Derive and verify an exact minimum number of probes that could have **certified** the three true differences if the oracle answers were already known. Report both a restricted set of available probes and unrestricted intervals. This is a lower bound for practical policies restricted to those probes.
3. Build real decision rules using only observed answers. Test both direct propagation and a choice with lookahead. Include first-appearance order, longest first, shortest first, and a random order. Permit these orders to skip every probe that is no longer necessary and stop immediately when justified. Include a rule checking each reader separately, with deduplication and propagation. Use the same unit costs and separately charge total words inspected. Validate every outcome and lower bound against exhaustive small problems. The clairvoyant calculation can use the answers only after all such decisions.

## Comparisons

Keep the same 60 books and 1,800 requests. Use the committed AZALEA reader compared with each of the five alternatives specified in ANEMONE, with the three direct leaders as the primary pair. Measure first from no probes, then on top of the original overlapping GARDENIA grid. State its prior query cost in full. Treat identical screens as zero contrast at zero marginal cost. Carry zeros through every average. Bootstrap whole books 10,000 times and reselect the best direct order in each draw. Distinguish the fixed universal requirement, fixed orders with adaptive stopping, adaptive ordering, and an unattainable certificate computed with the true answers. Do not equate any ideal bit saving with cheaper repeated inference or with a win on adaptive reading. A paired difference in a known grade is a measurement problem. It cannot certify what a human has learned from the book.
