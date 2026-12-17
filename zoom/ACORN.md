# Can the word field compress a probability law on real quotations?

[Exact law and limits](WALNUT.md) · [Derivation](THEORY.md#886-how-many-coefficients-can-be-eliminated) · [Original passage reader](ROWAN.md)

There can be an enormous number of possible unordered answers even with a small vocabulary. A real passage might contain only a few thousand legal answers. We need to know the **actual** dimension of the score map on those answers before claiming a large gain.

## Question and test

Take every passage in the 48 SQuAD training articles previously assigned to *check*. Use the original local MiniLM wordpiece offsets and the same normalization as the answer test. No questions, labels or desired answers enter the calculation. For each passage consider all contiguous intervals of up to 1, 4, 8, 16 and 30 wordpieces of its stored prefix. There is no request-specific truncation. Count the following separately at each cap.

- All possible intervals and all intervals with at least one normalized word.
- Distinct ordered normalized answers and distinct unordered bags, retaining repetitions.
- The rank of the expected F1 map over those nonempty bags. Sum exact ranks **by normalized length**, using the occurrence thresholds of the preceding theorem. The rank for intersection over union, or any positive mixture with it, is the number of distinct nonempty bags.

Report the sums, their differences and the distribution of ratios. Use an arbitrary normalized probability law over the **nonempty** intervals of each passage. Subtract one free coordinate per passage for the normalization throughout. Also count two numbers per original position as a conservative size for an endpoint model. This last parametric family need not represent every law. It is an important practical comparator because our neural reader usually emits endpoint scores, never a dense joint probability for every interval.

## Numerical safeguards

Use integer row operations over the rationals. Preserve the pivot rank during each increase of the interval cap. Independently test random small cases, direct rational score matrices and modular lower bounds for the first 64 passages in the stored order. Compare supplied offsets, token counts, normalization of empty results, equality on repeated words, and monotonicity of all cumulative counts. The public data contain counts and study-specific integer indices only. Keep all source text, word identifiers and intermediate rows local.

The primary question is whether replacing a distribution over **distinct nonempty bags** by an exact affine record of all expected F1 scores reduces the aggregate number of free coordinates by at least twofold at width 30. Also report the comparison with the raw nonempty intervals. If these differ substantially, identify which equality accounts for most of the apparent gain. The study does not measure storage of the trained model, storage after a particular integer encoding, the correctness of predicted answers or savings for a question about the entire book.
