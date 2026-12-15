# Can we afford to train on the whole candidate list?

The first 512-site evaluation on the fitting books returned the full gradient on 1,379 intact lists in a fraction of a second. Treat this as a new training option for the compiled index. We have seen existing title and question results. No evaluation outcome for this new family informed these choices.

## A learned correction with no full-text reread

For a fixed question the 512 entries are the same as those of the [fragment study](FRAGMENTS.md). Use its 287 scores per address and its scalar, cross-fitted logit as input. Normalize on the training titles. Provide the cost in words and relative rank statistics, without annotation locations or book identifiers. Estimate a bounded correction to each logit. Compare an address-specific network with one seeing what the top alternatives have in common. A shared context is a sum of the address features, once with near-uniform weights and once with the learned prior as weights. Represent pair differences through the current site and context. Keep all relationships permutation equivariant.

## Matched objectives

Use the 16 training titles and every question with all required paragraphs in the proposed 512. Retain all proposals on the other books including misses. Use the same initialization, batches, regularization, optimizer and update count for competing criteria. Compare the following.

1. Cross entropy for each positive against all negative sites in the question. Include the same training rule with no collective features.
2. An ordered partition criterion where every positive must arrive before every negative. Also blend it with the first criterion.
3. Joint reading survival under exponential patience, with the paragraph costs retained in the chance of completion. Use a randomized common scale per batch from 128, 256, 512 and 1,024 words. Include both the pure objective and a sum with half the per-positive loss. Compare with equal word counts to test whether actual cost is useful. Compare with mean blocker rate to test whether the integration repays its cost. Test a supervision-only loss matched to all cheap features if needed.

Use one through four required paragraphs and one shared score per address. The positive-first permutation is only for evaluating the loss. It never enters the predictor. Compare correction strength 0.5 and 1 and word price weights 0.5, 1 and 1.5 times the standard log waiting cost. Include the earlier fragment predictor with identical price adjustment and no additional neural calls. Select separately within each family, then between families on eight validation novels. Use complete plus half partial credit with equal title weight over one 1,024-word display and over the four previous budgets with locking. Keep the two contracts separate.

Report performance with the same primary, all-request, corrected and four-source panels on the 20 test titles. Compare against both the existing free and fully reviewed readers and the best ordinary direct control. Count losses to the previous readers. Report the cost and performance of learning separately from new-question inference. This comparison studies an additional inexpensive calibration layer. Every question still needs an index lookup and features. No claim follows about end-to-end speed from timing the gradient alone.
