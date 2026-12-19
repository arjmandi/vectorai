# Can we solve a passage-sized interaction through the question alone?

The early QA speed studies identify a first-read bottleneck. A 96-number code for each document token predicts where an answer lies. Its answer-only F1 is too low to bypass the reader in most cases. It looks at each token's relation to the question and its local neighborhood but does not propagate a relation from another part of the paragraph through the same question. A second issue is the cost of running an update for each passage token when a question has few tokens.

## Scientific proposal

For each question and each of the top eight addresses, predict a nonnegative interaction matrix between passage tokens and question tokens. A step takes a passage word to a question word, then to a passage word. This induces a reversible diffusion. Solve the stationary equation by eliminating the passage variables. The largest linear system has the length of the question. Use low-degree polynomial updates as approximations and validate predictions against the actual solve. Compare an otherwise identical network limited to one round trip, an equally long continuation of the original location model, and the original frozen model. The benefit of a stronger head and the benefit of the extra diffusion must be reported separately.

## Architecture and measurement

Use the same BGE layer, dimensions, quantization target, four training collections and reader weights as [APERTURE.md](APERTURE.md). Start from the original fitted locator. The initial reward comes from local hidden states, and a query-conditioned gate alters the reverse transition probabilities. Measure precision of the linear system, convergence of approximate solves, and sensitivity to turning off further propagation. Select epochs on tuning questions, then evaluate on the separate check articles before the two existing development panels. Use the same costs for calls and comparisons as the prior pointer. Unseen questions may be different. The development sets are follow-ups, with earlier aggregate results already known.

A positive result should survive comparison to a one-round trainable control and changes of domain. A cheap exit must be measured after text lookup, token inference, and building and loading a fresh collection. Keep the 10,000-request cost target and both quality floors. If the improvements come only from the cheap independent alternative, prefer that. Do not equate exact propagation with exact recovery of text.
