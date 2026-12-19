# Does the role-reversal test require a field?

This is a retrospective audit of the published [choice rows](results/swaps.json). We already know that all 256 selections are identical under projection, weighting, exact equilibrium and field generation. There is no fresh test set here.

1. Check all 128 source pairs against the grammar and references. Derive which slot has the right sender without seeing any model outputs. Recount each method, including questions where it changes a choice and the number of pairs where it gets both, only one or neither question right.
2. Keep the original metric as choosing **which sentence**. Also check a different possible interpretation, producing **the name of the recipient**. Give a diagnostic only the unordered set of capitalized words in the candidate pair and the named person in the question. Return the other name. Give a second diagnostic just the slot with the sender as its first word. The first cannot see who did what. The second uses the known grammar. Do not compare answer-only accuracy with source accuracy.
3. Derive the exact ranking of two passage scores for the original graph and weights. Check the graph, margins and decisions with the original encoder, field weights and generator. Measure how often the fixed standardization floor is active and how many distinct coefficient inputs are possible away from it. Compare each original choice to the independent score ordering and to prediction after reversing the two candidates. Include ties. Score every question. Keep the model's original random seed and grid, and test the original seed on that reordered batch.

These are census checks and a proof about a two-option test. They do not measure learning progress, general role understanding or book-level accuracy.
