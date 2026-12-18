# Can we correct a book reader's confidence without seeing a single answer?

[Goals](GOALS-UPDATE.md) · [Earlier local constraints](THEORY.md#968-a-source-probability-repair-that-helps-every-compatible-label-vector) · [Why nesting alone is insufficient](MIMOSA-VIEWS.md) · [Shortlist limitation](evidence/MIMOSA-FORECAST.md) · [Source rule](experiments/guten_marks.py)

**Exploratory scientific hypothesis.** Ask whether a proposed display contains the entire supporting quotation. A reader may give excellent answers individually yet assign probabilities to different displays that could never be true together. Can the book itself supply a correction? Use all physically possible supporting quotations, whether or not a trained boundary detector proposed them. This is separate from changing the source matching rule.

## What changes?

Suppose a book in miniature has three excerpts, "east", "west" and "east west". A hidden literal target may be "east", "west", "east west" or absent. The target "est" is found inside "west". A repeated letter such as "e" is present in all three excerpts. The possibility of such a target makes an assumption that disjoint excerpts can never both succeed **false**. The rule must accommodate partial words, arbitrary punctuation, repetition and omissions. It must not know what the answer is.

Use the 480 development and 1,800 comparison questions from the released books. Consider all distinct views proposed by [MIMOSA](MIMOSA-VIEWS.md) and [SYCAMORE](SYCAMORE-DECISION.md), their actual word positions and the combinations that can form legal nested paths. No reference words, grade or passage address from the labels enters a proposal. These models and their search work must be paid for in a timed system. Earlier models have already used the development books for selection. This study tests a further stage on familiar data.

For each **possible** literal marker $s$, let $h(s)$ be the binary vector giving the displays that contain it. Include the all-miss outcome and use unions for repeated occurrences. Construct the set of distinct vectors without any label. Estimate each display's chance of success with a direct reader. Then project the estimates toward the convex hull of these vectors through an evolution in the space of predictions. Report a bound valid at the resolution actually achieved, including unfinished solves.

## What would count as a result?

1. **Scientific.** Give an explicit method to construct the possible outcomes from only visible source material and a proof of a reduction in total squared probability error for *every* compatible target whenever the numerical certificate is positive. Verify the outcome set against independent substring enumeration on small books. For the actual data verify that every observed outcome vector belongs to the constructed set. Report the bound, measured errors and unresolved cases with all requests included.
2. **Architectural.** Compare with the unrepaired estimates, simple local implication constraints, one update, and direct alternatives using the same measurements. Include an independent choice at each width with exactly the same repaired scores. A bound on probability error cannot establish the choice of a more useful passage.
3. **Engineering.** Count the text, duplicates, memory, patterns, solver steps and processing time. Measure what a coarser solution loses. Keep the work needed for the original proposals visible. This scientific test alone cannot establish cheap live service.

## Evaluation contract

Keep exact source positions, 48, 112 and 224 whitespace words, no cuts through protected sentences, narrow to wide containment, all failed searches and all missing targets. Use 10,000 paired book draws with reselection of the strongest comparator, the original and expanded competing methods at each width and the mean, and a simultaneous check. Require the complete semantic zoom criteria separately. This trial can establish success at showing a phrase. It cannot alone establish the meaning of an answer.

Lock the feature definitions, learning and evaluation choices before fitting. Treat probability calibration, predicted word choices, human meaning and time as distinct outcomes. [Predd and colleagues](https://arxiv.org/abs/0710.3183) establish the connection between coherent probabilities and proper scoring. [The classical suffix automaton](https://www.sciencedirect.com/science/article/pii/0304397585901574) and [document retrieval by sets of source texts](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445192/) provide the indexing ideas. Our experiment concerns the exact set for legal multi-part displays, its use under finite computation and its effect on a real book decision. No priority claim is implied.
