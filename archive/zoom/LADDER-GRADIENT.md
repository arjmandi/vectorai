# Can we learn a resolution-dependent target for each word?

The earlier training objectives ask which aligned pairs are present in an optimal subsequence, or in a weighted ensemble of matching paths. Two copies of a word may be interchangeable. Matching one of them does not tell us what extra content we gain by revealing it now. Here the differential equation concerns the **gain on revealing source material**, which can change with the current view.

## Mathematical target

Let $F(S)$ count the longest common subsequence of normalized visible terms and the target. Each independently visible unit is one source word with zero or more terms. Let $G(p)=E_p F(S)$ be the expectation when each word has an independent visibility probability $p_i$. A partial derivative is the expected difference of two constrained optima with the word forced in and out. Derivatives of pairs distinguish substitution from complementarity. A path $p_i(t)$ obeys

$$
\frac{d G}{dt}=\sum_i p'_i(t)\,\partial_i G(p(t)).
$$

The integral of a single partial over the uniform diagonal is the classical Shapley value. See [Owen's multilinear extension](https://doi.org/10.1287/mnsc.18.5.64). Sequence order requires its own dynamic program. [Tiskin's work on semi-local comparison](https://arxiv.org/abs/0707.3619) provides useful context. Our aim here is a learning target for an evidence-preserving reader. No claim of inventing these underlying concepts.

## Tests

- At a given background of revealed words compute every one-word gain and every neighboring two-word interaction exactly by joining the best compatible forward and backward alignments. Keep term order inside each address. Compare every deletion and insertion with exhaustive scoring on short instances with ties. Verify the differential identity by exact enumeration on tiny games and check estimates at several integration resolutions.
- Train one model on a stratified Monte Carlo estimate along the full diagonal. Train a second on derivatives near the reading limit for that resolution, with higher visibility for the sentences the earlier local reader ranked highly. Use 16 independent strata per objective. Target the expected match gain, chance of a positive gain, chance both neighboring words improve the score over either alone, and simple reference mention. Only the first channel has a Shapley interpretation for the full uniform path. Use the same model family for the ordinary and probabilistic alignment controls. This estimates marginal **count**, not F1, the realized utility of a batch, or the causal effect of an abstract concept.
- Compare on development before committing to a held-out test. Interpret any difference jointly with the context-free supervision, whole-sentence baseline, masked features and minimum excerpt lengths. A better proxy alone cannot establish the three-level goal.
