# Can we make both ends of a quotation guarantee exact?

[Original proposal](HOLLY.md) · [Lower construction](THEORY.md#1046-a-coarsest-pairing-that-is-worst-for-every-visible-set) · [Initial enumeration](results/holly_exhaustive.csv) · [Nutz and Wang, Corollary 2.4](https://www.math.uwaterloo.ca/~wang/papers/2021Nutz-Wang-AAP.pdf#page=8)

**Exploratory refinement after the initial enumeration.** On a single cell per passage the elementary upper estimate was loose on 51,395 of 252,138 record and display combinations, even after capping the sum by the total mass. Test the order information that the elementary estimate discards. Keep all earlier results.

## Which constraint matters?

When each cell has at most $W$ words, where $W$ is the longest legal quotation, two endpoints inside one cell automatically satisfy the length limit. A start in an earlier cell and an end in a later one automatically respect order. The only other constraint is that the end moved back by $W-1$ must precede or coincide with the start. In both situations a single directed matching problem suffices.

Construct the pairing by processing low to high and using the most recently available compatible units first. Show or refute that it *simultaneously* maximizes the probability of complete inclusion for every display, including unions of separated source runs. Derive a formula from the smallest number of outstanding units along an axis. Test whether any single pairing can work when the cell itself is longer than the longest legal quotation. Keep valid but possibly loose upper estimates in such cases. Do not silently relax the length limit when claiming a sharp result.

## Verification

Reproduce the original exhaustive population, for every passage length from one to five words, every possible maximum quotation length, from zero to four discrete units and cells of width 8, 4, 2 and 1. Count all subsets of the positions, including disjoint presentations. For each distinct stored record check all assignments compatible with the two sets of margins and the width constraint. Verify both constructions and every claimed equality, compare the estimates with the earlier ones and check what fails in the larger cells. Include the separate four-word conflict with start masses at 0, 1, 2 and last-word masses at 1, 2, 3 with $W=3$. Independently check the directed formula against the paired support.

The upper law concerns possible forecasts. It does not show that the reader understands the text or that the record is cheaper to use. The [book test](HOLLY.md) still requires its own frozen rules, careful comparison with direct evaluation and the original source marks.
