# Freeze the measurements and fits for the book experiment

[Problem](SYCAMORE.md) · [Feasibility](evidence/SYCAMORE-CHECK.md) · [Objective](THEORY.md#992-a-proper-screen-score-and-the-cost-of-its-derivative)

## Measurements

Keep the existing raw sixteen-word TULIP profile with its out-of-book word measurements and all 32 earlier proposed regions. Add HAZEL in three stages.

1. **First** uses only next-token likelihoods at the root. Reconstruct the one-level tree, remove every later edge, ignore all continuations and divide a shared first token equally.
2. **Prefix** resolves ties to six tokens. Use the direct and conditional probabilities, versions tempered at one quarter, the per-token score and the one-token law. Features measure probability at the proposed beginning, near it and across the interval, distances to leading answers, support and ambiguity. No stop information is allowed.
3. **Copy** adds the four measured continuations. At each representable cut distinguish a forced terminal token from an observed opportunity to stop. Compute raw preference, the survival law from §989, mass at the proposed end and close to it, and compatibility with the same beginning. Missing copies have no observed mass and explicit availability features. An unobserved, censored or forced end cannot itself count as a vote. Include the two scores at observed cuts and local alignment for the direct controls.

Candidate boundaries can lie outside those four copies and the eight observed regions. Use absolute word coordinates. Keep the 224-word limit for candidate intervals and exactly the same geometry, local class targets and feature availability for every full comparison. Do not copy a score across a passage break.

## Estimation

The three earlier regional targets, ensemble and exact local span-target construction are unchanged. Fix the regional regression to TULIP's raw16 measurement and its previous boosted-tree parameters. Fit a separate estimate for each of the three acquisition stages. For the conditional intervals, train a classifier over all punctuation proposals for the block containing the marked midpoint. Keep the earlier soft joint targets using scale 1.5 for total endpoint distance and scale 2 for missing words. Groups with a single candidate need no conditional training. Compute the screen loss using both endpoints after closing protected sentences.

Train the following heads on identical columns within each stage. The first, fourth and fifth use conventional interval classification or separate endpoint supervision.

| Head | Additional loss relative to exact joint classification |
|---|---|
| exact | None |
| field | 3 times the average whole-interval placement loss over 48, 112 and 224 |
| gentle | Once the same whole-interval loss |
| separate | 3 times the mean of the six endpoint placement losses |
| near | Substitute the earlier symmetric distance targets, scale 3, with no placement loss |

Use 110 trees, 11 leaves, maximum depth 4, minimum 42 examples per leaf, learning rate 0.07, 63 bins, L2 regularization 2 and seed 65907. Exact and near use the earlier implementation. For a screen loss multiplier $c$, use the exact logit derivative with a positive diagonal surrogate $\max(10^{-7},(1+c/2)p_i(1-p_i))$. Do not alter the tree counts based on unseen performance. Keep the complete training schedule for every reader, including controls that do better. Preserve model, observation and prediction fingerprints. No development or evaluation targets enter the fit.

## Preliminary checks

Before the full fit, use the four books from HAZEL-FIRST for a short training-only rehearsal of 12 rounds on every head. Verify the logits of the earlier classification gradient against the new implementation at multiplier zero. Check all training feature groups by an independent score hash after reopening. Repeat the rehearsal in a fresh process. For the full fit require complete and independently repeated HAZEL readings as registered for the fitting books. Use the same files without access to the labels at prediction time. The display choices, prior baselines and pairing rule will be frozen before examining new development performance.
