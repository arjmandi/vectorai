# Can a field recover a joint distribution on source intervals?

[Scientific question](SORREL.md) · [Limits of one center](evidence/SORREL-LIMITS.md) · [What probability repair failed to fix](evidence/SORREL-ORDER.md) · [Reader inputs](CUMIN-READ.md)

This is an exploratory attempt at semantic zoom. The original Natural Questions full-page results are known. The supervised full-page decisions and English transfer labels are still unscored. No test-page annotation, membership flag, human passage or oracle adjustment may be an input. Start with **one** reader per decision, all 16 originally selected candidate slots and no new neural calls. Work first with the supervised reader once ready. Include the old portfolio in the final test.

## Joint source representation

For every actual neural crop put positive reference intensity on every legal contiguous answer of up to 30 WordPieces. These include positions the original short list never forwarded. Use conditional start-plus-end logits within each crop and a calibrated estimate of at least one visible literal answer in that crop. An emitted multi-run answer gets a separate state. Repeated observations of exactly the same source run point to one state. Unseen positions in the article retain their text but do not get an unearned answer prediction.

Treat the acceptability of an answer in each distinct state as the presence of a point in a Poisson model. This allows different annotations to be present together. Its assumption of independent point counts is a model to test. No such independence is required in scoring. A row of A records whether a state is an exact proposal, contained by the actual words of a proposal, or contained by a neural input. Convert each probability p to a positive intensity d = −log(1−p) after clipping. For reference intensity π and weights λ fit a nonnegative vector ν by minimizing

$$
D(\nu\Vert\pi)+\sum_i \lambda_i D((A\nu)_i\Vert d_i),
\qquad D(a\Vert b)=a\log(a/b)-a+b.
$$

Derive the dual gradient field. Compare exact coordinate minimization with an independent solver on small random cases. Use a primal-dual gap as a certificate. Prove when field coarsening followed by expansion preserves the fine solution. Measure the actual number of states, groups and coordinates, errors at different precisions, support loss and cost. An exact identity is not evidence that a differential equation is the fastest implementation.

## From the field to words

Under this model, finding at least one completely visible answer has probability one minus the exponential of the negative total covered intensity. Maximize covered intensity, using the full guarded hull for multi-run proposals as a conservative restriction. Preserve the budget, original positions and guard. Measure truncation error and compare resolutions on the same input. Actual references may be multi-span. Test on their true positions. Use the original nested and independent placements and allow starting with the largest screen. All direct alternatives can use every endpoint observation, the identical shortlist, the same source-word budgets and placement machinery.

In addition to the prior 136 and 180 alternatives and updated reader controls, compare direct endpoint probabilities, crop weighting, arithmetic and product combinations of observations, direct scores on every proposed answer, tree repair, one update, and direct calibrated prediction with these signals. Use matched ablations to separate the gain from all endpoints from the gain of solving the field. Freeze the planning menu and tie rules before looking at new full-page outcomes. If a method is dominated at selection, retain the result.

## Decision criteria

Use the full fixed panel first, then the familiar and other panels with all questions retained. Require paired title-resampled improvements from 10,000 draws over the best relevant direct choice per width, reselected on each draw. Include one fixed control, matched nesting and guards, separate tests of the exact pointer and its evidence. Compare all widths and the mean and report the simultaneous check. Distinguish algorithmic claims, engineering time for this step, and total fresh-query service time. Keep GINGER transfer labels unavailable for choosing any setting.
