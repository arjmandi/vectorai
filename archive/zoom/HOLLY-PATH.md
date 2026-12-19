# Can uncertainty about shared excerpts stop us reading the rest?

[Bounds](evidence/HOLLY.md) · [Decision rule](THEORY.md#1048-refining-only-an-undecided-path) · [Motivation](evidence/MIMOSA-PAIRED.md)

**Exploratory design.** A display is a finite set of source positions. It is affordable on a screen if it contains at most 48, 112 or 224 words respectively. Earlier words must remain visible. A hit means that the entire hidden source interval is present. Use the same nonnegative integer interval measure and the same offered displays throughout a decision. A view's score is its total hit mass divided by a fixed positive integer and rounded **down once**, after adding all runs. The path objective adds three such scores. Maximize the sum with lexicographic priority on the three indices in the sorted list of distinct views. Do not divide a long run at a display separator unless the separator is a real gap or a physical passage end.

## Comparisons

1. Compute the exact score of every distinct physical run called for by the menu, then solve the ordinary path problem. Also keep the possibility of a direct law evaluated only where needed.
2. Start with the uninformative interval from zero to the entire known passage mass per run. Cap each displayed subtotal by that passage mass. Take the path with best upper sum. Certify it by the margin rule, or measure every unresolved run it uses. Share exact measurements across the menu. Continue until the selected path is certain.
3. Apply the same rule with the elementary marginal bounds. Then use the ordered marginal bounds with precisely the same information. At cell size one the initial display scores must be exact.
4. For the ordered rule also cancel common runs before comparing the upper winner to its challengers. Keep the rounding residue in the difference bound. A path that uses one display twice may not be charged twice for measuring it. Preserve the tie rule even when intervals overlap. Add the containment bound for subsets. Compare actual choices to direct exhaustive placement. Use only a certified win to exit, never a confidence threshold.

## Verification before books

Check the top path against explicit enumeration of nested triples, including ties. On passages up to five words check every legal weight assignment of total mass at most four, for each maximum quotation length. Allow display widths that differ from the production budgets so all three screens have work to do. Include all subsets in the menu, use a positive divisor greater than one and allow empty displays and repeated indices. Test arbitrary omissions and multiple physical passages separately. Check every shortcut against the ungated solution. Count the number of initial exact decisions, additions of exact measurements, repeat uses, most rounds, disagreements and whether canceling common material ever helps. A unit here measures one distinct run probability, not an expensive model call.

Freeze a separate book specification before running it. Distinguish the raw work of building the marginal grid, measurement of individual run scores and decoding an actual nested path. A dense table that has already evaluated every answer can simulate information acquisition but cannot establish a saving on calculating that table.
