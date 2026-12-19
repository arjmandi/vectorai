# Next question about relationships

Can a nonlocal field use contextual evidence from other positions when several readings fit the paid signs? In the [377-byte development failure](turn.md), one pronoun received only three individual signs. A mistaken comma got more than 99.9% of the mass in a region with 26 sites. An exchangeable frequency model has no syntactic information. More accurate integration would still give the same comma.

Investigate position-sensitive attention with queries, keys and values recomputed from evolving continuous states at every derivative. Keep the 768-channel contextual target, separate development data, independently fitted equal-rate direct policies and the existing post-read verifier. Compare a position-only control, disabled attention, frozen neighbors, one evaluation, finite direct networks and a direct policy with the same observations. A useful interaction must earn its gain against the direct policies. No field solver is being trained.

## Inventory before grading

Use the local [MRQA](https://github.com/mrqa/MRQA-Shared-Task-2019) RelationExtraction development file, SHA-256 `845668398356208246605fa1f363de63b45848c946d56514edcc8d00d12530ea`. This is a question-answer formulation of [relation extraction](https://aclanthology.org/K17-1034/). It is separate from the earlier retrieval experiments. It cannot certify reasoning, denial handling or counterfactual behavior by itself.

Start with inventory only. Group identical contexts and join sources transitively for shared 24-piece or 16-casefolded-word runs or identical normalized question strings. Assign the first 20% of groups ordered by their smallest context digest to development, rounding up. All remaining groups are reserved. Keep all questions including ambiguous, repeated or unanswerable ones. Check for cross-corpus overlap with shared calibration. Do not inspect reserved predictions during development. Lock actual rates, procedures and primary comparisons separately before any reserved scoring.

## What the inventory allows

[Inventory](relation-split.json) · [Grouping](relation_data.py). The development split contains 418 passages, 16,908 positions and 586 questions. The reserve contains 1,675 passages in 1,670 groups with 63,673 positions and 2,362 questions. Neither contains a 24-piece run from the 32,768-piece cased calibration stream. That check says little about very short passages. There are 82 and 355 passages shorter than 24 pieces respectively.

The median source lengths are just 33 and 34 positions. The 32-byte header alone would dominate several examples, and no individual passage can supply a 224-word answer view. Test grouping natural statements into a single paid document. Keep related sources together, count the separators, fit without source boundaries or questions, and supply no free map from question to location. Every answer must be located in the full reconstructed sequence. The individual contexts still have no demonstrated long-range dependency. Any across-context composition test needs its own ground truth.
