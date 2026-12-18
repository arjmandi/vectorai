# Freeze word prediction before examining any new grade

[Target](MARIGOLD.md) · [Earlier gaps](evidence/DILL.md) · [Nearest control](evidence/TULIP.md)

Only the original 24 training books may contribute to estimation. Recover word types from the 32 frozen passage cores including their observed margins. Treat the same normalized surface with the same spelling as one type within a request. Supply one row per possible first, second or third copy, capped by the number of occurrences in the union of the observed regions allowing overlap. Give unseen types zero utility. Keep **all words** in each proposed answer's length. Derive the target by comparing counts with the training reference. An occurrence need not be adjacent to earlier copies in the answer.

## Model families

1. **Lexical** has frequency and shape, overlap with the request, nearby question density, position and sentence, passage rank, the existing reader's predicted answer start and end and relative match strengths from the 32 observations.
2. **Terminal** adds the earlier cross-fitted word predictions for eight locations, the old question-likelihood and passage scores, plus empty and final prefix measurements.
3. **Raw** also has the surrounding relevance observations on the eight-word grid including sentence ends. Keep the final score, a late average and intermediate layers.
4. **Changes** adds signed changes and direct moving averages around each source position. Include both short and longer windows. It is the strongest conventional feature control.
5. **Transport** also solves a first-order smoothing equation in both directions. Use characteristic lengths of 3 and 12 words. Keep separate positive and negative signals, plus selected underlying word and answer-location scores. Do not mix the end of one proposed region with the start of another. Offer a check with the same calculation as a direct weighted sum.

Summarize occurrence features by type, with maxima for all channels, selective additional statistics and a query-relative rank or shift for the most informative scores. Do not learn identity embeddings for author, question or book.

Use binary log-loss boosting with fixed 130 iterations, 15 leaves and depth 5, a minimum leaf of 50 examples, learning rate 0.065, L2 penalty 2, 63 bins, deterministic CPU operation and seed 801729 for copy probability. Clip probability for a subsequent copy to the earlier one. For each family, fit a shared multi-output ensemble on training occurrences with positive labels, for the seven reciprocal moments at both original and question-deleted lengths. Use 72 extremely randomized regression trees, a minimum leaf of 32 occurrences and a random 0.6 fraction of features per split. Retain the empirical distribution within leaves as a check. A zero residual length is permitted in training. In evaluation the deleted-word answer can only take contributions from surviving types. A positive occurrence of such a type implies positive residual length in its own training example. Use a minimum training length of one for the conditional regression, including in the direct control.

Compare the seven measurements to a constant length (20 raw, 13 after question deletion), conditional arithmetic mean and direct conditional length law. A separate exact arithmetic check measures the representation approximation. It is insufficient to identify a model-quality gain if the same distribution can be evaluated directly.

Use new measurements only in fits and predictions until the decision rule for choosing a display is written and sealed. Keep private model files, book tokens, per-type scores and any inferred distributions outside the publication tree. Include SHA-256 receipts and anonymous counts.
