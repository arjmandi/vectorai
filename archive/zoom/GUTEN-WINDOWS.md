# Can we plan a continuous zoom without checking every display?

[Book task](GUTEN.md) · [Earlier interval recurrence](THEORY.md#80-the-best-uninterrupted-window-at-every-level) · [Search for plausible locations](GUTEN-FIELD.md)

## Why moving the window is a separate problem

Suppose a reader is uncertain between two possible supporting phrases. One fits near the left end of today's excerpt. The other might be a few sentences farther on. A sensible excerpt can leave room to expand toward the second phrase. Simply centering the strongest location can make a later choice impossible. Assume the reader has a list of possible evidence intervals with nonnegative weights. In this experiment a single interval represents a possible *complete* supporting phrase. Its credit arrives only if the whole phrase is visible.

Fix 48, 112 and 224 words. For each width let the display slide across the source. When the rightmost word of a possible phrase first comes into view its mass enters the score. When the first word of the phrase disappears that mass leaves. Integrate these signed changes to recover the score. Maximize the sum at the three widths over nested displays. Nonnegative additive weights are important. A new arbitrary neural cost at an intermediate position can invalidate the reasoning. The accuracy of the predicted weights is an independent issue.

## Hypothesis

**Planning future choices creates no new kinds of change points.** With any finite number of increasing widths, every upward jump of the best cumulative score occurs where a phrase could enter and every downward jump where a phrase could leave. It suffices to visit the current width's events. Report the exact earliest displays and compare with the usual sliding maximum over all legal starts. Include controls choosing independently, growing from the short display, and shrinking from the long display. The optimal cumulative score cannot improve on independent choice without nesting, but can improve on either greedy direction.

## Controls before any graded test

- Require exact integer agreement in positions, scores, and the sum of predictions with dense scanning at all three widths. Use nonnegative discrete masses for both. Break ties by the earliest largest display, then by the earliest next smaller display and so on. The greedy methods break ties at each step by earliest start.
- Include grids at steps of 16, four and one whitespace words with their origin at the beginning of each book. Widths remain the same on all grids. Report the best score lost, changed starts and complete phrase recovery. Keep the final partial grid cell out of an aligned display. A finer aligned grid always permits the previously best plan but may move it.
- Recheck against enumeration of every nested sequence on short random examples, including exact ties and phrases too long to fit. Compare the sparse and dense solvers on every request of the selected primary test condition. Report work, medians of aggregate times over at least three balanced rounds, the number of books, and exact differences. Include preparation of the algorithm's own event lists in the solve time. Separate feature preparation, candidate modeling and reading costs.
- The model-fitting details and numerical mass conversion will be fixed separately. The solver needs no label, and no display computation here consumes a model call. No fitting, validation or test labels were available at the time of this design.

The field describes the value of sliding an excerpt. In this formulation changing resolution in the differential equation, enlarging the quotation and obtaining a new neural observation are three distinct controls.
