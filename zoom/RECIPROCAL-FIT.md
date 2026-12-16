# Predicting a link in both directions

[Question](RECIPROCAL.md) · [Earlier first-three experiment](evidence/ROOTED.md)

## Data

Use the independently aligned fitting examples with one unique location for each marked passage and no duplicate target within a question. Parse every question and every source paragraph for words with letters, using the earlier tokenizer and stop list. Compute paragraph frequencies and the fraction of occurrences beginning with a capital from this edition only. Word matches for prediction are whole, case-folded tokens. The training diagnostic of the supplied links uses normalized substrings as before. No supplied linking term or source tag enters a feature.

Compute single-passage features using the 512 out-of-fold nomination scores, four positional scores, position in the text, actual words, query statistics, lexical matches, capitalization and frequency. Unlisted passages carry explicit missing indicators. Landmarks are the eight highest-scoring nominees of at least 30 words. Keep them first in a local address space, followed by other eligible nominees, then the remaining eligible paragraphs in edition order. A preexisting issue with the edition, duplicate or unlocated source still counts according to the original evaluation panel.

For an edge present in both directions use the same common word statistics. Divide shared terms by question visibility. Measure the strongest capital and ordinary links, terms outside the question, proximity of the two passages and the support of a **conjunction** of two distinct shared words. Count paragraphs containing the two words using the intersection of their bitsets. Include exact whole-word matching and article-wide statistics for this predictor. Keep direction through the different source and destination features. The ablation has both individual records but lacks these joint features.

## Learning

Use the 16 training editions exclusively. Retain every positive in each comparison. In the marginal model include the leading 32 locations and sample 48 other negative passages uniformly without replacement. In the conditional models every marked paragraph is a source. If that source is a landmark, include the leading 24 eligible locations except itself and sample 32 other negatives without replacement. For non-landmark sources include all eligible neighbors, the eight landmarks. The target for a second marked address is $1/(h-1)$ for $h>1$ distinct marked passages. It is zero otherwise. Include inverse inclusion weights for sampled negatives. Use seed 87241 plus the book's zero-based index for the draws. Share the conditional samples. The sample excludes edges that would be unavailable in the prediction graph.

Fit CatBoost with the cross entropy objective, 224 trees, learning rate 0.075, depth six, leaf penalty 8, 64 borders, up to 2 threads, seed 87241, no bootstrap and no split score noise. Normalize the observed weights to an average of one. Use the same settings for the two conditional fits and the marginal predictor. The raw logistic predictions are rates at inference. They need no forced row normalization. A stochastic interpretation requires calibration and a valid row sum. The exact generator of continuous mass transfer uses the sum of rates as its exit intensity and works even when estimates do not sum to one.

## Checks

Record fit counts, observed and weighted label masses, number of input features, ranks of the marked addresses with and without the length filter, peak graph order and serialized model identities. Test the lexical features against an independent implementation. Check the two sparse solvers against dense solutions with synthetic reversible and inconsistent observations, uneven numbers of outside passages and zero-strength cases. Use the same coefficients for the one-step and converged solutions. Before any new development grading set all candidate strengths, display prices, controls and interval calculations in writing.
