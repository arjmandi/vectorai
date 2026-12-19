# Can the order in which readers change their minds help resolve a negation?

[Isolating earlier judgments](evidence/BALSAM.md) · [Errors involving unknown answers](evidence/BEGONIA.md) · [Where the intervention acts](evidence/LOBELIA-FIT.md) · [Ordered clues in retrieval](evidence/GLIMPSE.md)

**Exploratory scientific hypothesis, before grading the five new readers.** Two readers can agree now and still differ in what led them there. One changes its answer when it sees the first sentence. Another does so when a later qualification arrives. Can a field that remembers these changes improve the final answer as well as the first one? The input is the actual sequence of responses to a request. No other version of the question can enter a decision.

## Representation and resolution

The source is the existing CondaQA record. Use all 7,240 items and 2,057 complete-or-partial groups without changing the displays. Keep the 89 unsupported references as errors. Each of five English readers and six earlier score streams supplies three scores at the question only and at each successive view. Use the same previously fixed canonical computations when available. Convert a triple to two independent class contrasts relative to unknown. Divide by fixed training scales. Optionally squash very large contrasts. Include the amount of visible source text. An unchanged view must give the same answer a second time. No future view or maximum passage length may enter a current prediction.

Follow a piecewise linear path $X$ through the measurements, starting from the shared zero point (no preference). Integrate
$$
dA_{ij}=X_i\,dX_j-X_j\,dX_i,\quad A(0)=0.
$$
This captures relative order and sign. It costs a matrix of numbers per state, which must be included in the comparison. The origin-to-question step contributes zero. The question-to-first-view step can already contribute a nonzero area. A straight interpolation to a finer grid cannot add information. Actual extra observations may.

The second-order representation follows [Chevyrev and Kormilitzin](https://arxiv.org/abs/1603.03788). [Controlled differential equations](https://papers.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html) are also established as a way to model observation sequences. This applies a known integral to a different measurement. It does not claim a new equation.

## What must be ruled out?

1. An improvement due solely to ensembling stronger readers. Give direct methods all the same measurements, and report readers alone and the untrained means.
2. An improvement due to history available only to one method. Include the entire legal sequence for direct methods. Give them ordinary quadratic interactions, including a model that can express the new integral in closed form. Check the numerical identity. Charge equal model calls.
3. An improvement due to the choice of labels, optimizer or small calibration panel. Fit on 1,110 development requests with held-passage predictions for selection. Earlier base readers have used this split for model selection. No development contrast is independent validation. Pair every fitted intervention with corresponding simpler direct fits. Keep the older results and compare to their entire envelope.
4. An improvement due to seeing a related question, a future display or hidden metadata. Change the unseen suffix and reorder unrelated requests. Require all earlier predictions to remain unchanged.
5. A gain in a score with a loss of meaning. Record complete groups, single answers, all three views correct, changes from correct to wrong, unknown recovery and both sides of scope changes. A passage supplied in the benchmark does not test whole-book retrieval. This is a separate semantic evaluation, not the complete zoom acceptance test.

Precommit the estimator, observation transformations, controls, selection rule and uncertainty procedure before fitting. Require paired gains at every nonblank width and on their average to count as a win here. A positive history effect alone does not establish a benefit from the area.
