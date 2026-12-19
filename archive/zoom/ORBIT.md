# Can we build the memory in one pass and read it without a separate bias mask?

**Problem.** The [story reader](FOLIO.md) has two avoidable costs. It processes an extra copy of the story to elicit plausible queries. Then every future request must apply a different additive weight at each retained position in each head. We want to see whether we can remove the additional pass and the explicit bias mask without giving up the value of those weights.

## 1. Science

Rotary embeddings move a fixed query around a known orbit. Each pair of coordinates solves a two-dimensional linear differential equation. We can predict exactly what would happen if the **same internal content** appeared one token later. The trajectory of a real model uses different content as well. Test how far that assumption carries to new requests.

Represent weighted attention logits as inner products with one additional coordinate. Reduce the width by one, using a matrix that minimizes the average squared error of centered logits and their derivatives along the rotary path. Use the same change of variables on future words, which have zero bias. The minimum refers to a particular weighted quadratic criterion, with a distribution over possible keys and probes. A causal softmax, the next layers and human accuracy can disagree with it.

## 2. Architecture

Record internal queries at a sample of story positions while writing the document. Rotate their content to possible future positions. The writer will know the question format but cannot see the question, choices, suffix length or labels. Compare probes left in their old positions, transported probes and queries from the repeat pass. Keep the true absolute rotary positions in every serving method.

Hold the selected positions fixed within each comparison of field fits. Compare the full numerical field of the chosen bank with its rank reduction. Include a plain deletion of the bias and a reference method that shifts just the keys. The least expensive bias method might be to change nothing. For a test of the transformation itself, keep values fixed. A separate refit may help all approximations.

## 3. Engineering

The two-sided transform can use one vector dot product and one scaled vector addition for each new query and key. Original projections and feed-forward layers still run. The transform consumes bandwidth and may round poorly. Test its effect on actual numerical outputs before proposing a serving improvement. Time all changes, including the collection of internal projections, and count the persistent correction vectors. A theoretical saving in operations alone is insufficient.

## Related methods

[RoFormer](https://arxiv.org/abs/2104.09864) gives the underlying rotation. [TriAttention](https://arxiv.org/abs/2604.04921) uses trigonometric distance preferences. [Shared future-attention directions](https://arxiv.org/abs/2611.40486) also correct for rotation. [Attention Matching](https://arxiv.org/abs/2602.16284) fits a reusable compact bank. [Folding attention biases into keys](https://arxiv.org/abs/2610.36520) fits a shared direction and refits values after rounding the keys. [KQ-SVD](https://arxiv.org/abs/2512.05916) and [AttSVD](https://arxiv.org/abs/2610.06927) use low-rank attention geometry. Here the particular question is whether the position derivative and the extra bias coordinate together let us remove one dimension at little cost. Our derivation uses the standard low-rank approximation theorem. We make no priority claim for rotary transport, folding, least squares or singular-value decomposition.

The [matched-budget audit](https://arxiv.org/abs/2607.11942) is a reason to compare against strong question-blind baselines. We will label results on the first layer or training documents as diagnostics. Only a separate comparison on untouched documents can speak to generalization.
