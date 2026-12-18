# How many words in the first decision would a perfect reader have to reconsider?

[Previous guarantee](evidence/DOGWOOD.md) · [Grading](GUTEN.md) · [Source protection](AZALEA-SCOPE.md) · [Goals](GOALS-UPDATE.md)

**Exploratory oracle analysis before any new counts.** The previous safe selector recovered every possible additional hit for the original anchor, using the existing menu. At 48 words even the oracle found no additional hit. Does this come from the limited menu or the guarantee? Let the oracle use **any word set in the complete book**, keeping the same word budgets and requiring exact original spans. No new retrieval or ranking model is being evaluated.

## What changes?

Keep all seven fixed nested starting choices from [the previous study](DOGWOOD.md). The primary anchor is the original uncorrected coupled forecast. For a given question, level and candidate new path, count original word addresses missing from the new path at the corresponding width. The price of a change is the greatest of the three counts. A word can never disappear during expansion of the new path. This price measures how much the *first decision* would have to change at design time, before any screen has been shown. Zero protects every original coordinate at all three widths.

Give the diagnostic the complete answer key after freezing all starting locations. Minimize that price exactly over all new nested paths containing the marked quote at a specified width. Assume each cue-bearing sentence must be wholly retained or wholly omitted. Preserve the same whitespace count and the physical boundaries between passages. Count all occurrences including duplicate quotes at different addresses. Give an unsuccessful case a price of infinity. Compare to the same problem with the cue restriction removed. Retain all 480 development and 1,800 comparison questions including missing targets. Do not equate any diagnostic gain with an improvement in the delivered reader.

## How will we check the result?

Use indivisible groups for protected sentences and single words elsewhere. Verify the optimum by exhaustive enumeration on tiny examples. Reconstruct the words for the optimum at every feasible width, check the exact price, nesting, capacities, cue guard and presence of the source phrase. At price zero compare against the restricted physical ceilings. At the maximum price compare against the unrestricted guard or plain source ceilings in the previous grading code.

For each width report cumulative counts at prices 0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 112, 160 and 224, and compare the primary to the earlier menu with 10,000 paired book draws. Give individual and simultaneous confidence limits. Report the first price where the absolute counts match or exceed the strongest protected direct alternatives at all widths, with the full comparator pool reselected per draw on the 60 books. These estimates are necessary amounts of freedom in the given family. They do not predict the quality of a reference-free policy. Separately study the alternative rule that preserves literal copies without fixing their locations.
