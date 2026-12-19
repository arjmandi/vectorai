# Next question about relationships

Can a nonlocal field use contextual evidence from other positions when several readings fit the paid signs? In the [377-byte development failure](turn.md), one pronoun received only three individual signs. A mistaken comma got more than 99.9% of the mass in a region with 26 sites. An exchangeable frequency model has no syntactic information. More accurate integration would still give the same comma.

Investigate position-sensitive attention with queries, keys and values recomputed from evolving continuous states at every derivative. Keep the 768-channel contextual target, separate development data, independently fitted equal-rate direct policies and the existing post-read verifier. Compare a position-only control, disabled attention, frozen neighbors, one evaluation, finite direct networks and a direct policy with the same observations. A useful interaction must earn its gain against the direct policies. No field solver is being trained.

## Inventory before grading

Use the local [MRQA](https://github.com/mrqa/MRQA-Shared-Task-2019) RelationExtraction development file, SHA-256 `845668398356208246605fa1f363de63b45848c946d56514edcc8d00d12530ea`. This is a question-answer formulation of [relation extraction](https://aclanthology.org/K17-1034/). It is separate from the earlier retrieval experiments. It cannot certify reasoning, denial handling or counterfactual behavior by itself.

Start with inventory only. Group identical contexts and join sources transitively for shared 24-piece or 16-casefolded-word runs or identical normalized question strings. Assign the first 20% of groups ordered by their smallest context digest to development, rounding up. All remaining groups are reserved. Keep all questions including ambiguous, repeated or unanswerable ones. Check for cross-corpus overlap with shared calibration. Do not inspect reserved predictions during development. Lock actual rates, procedures and primary comparisons separately before any reserved scoring.

## What the inventory allows

[Inventory](relation-split.json) · [Grouping](relation_data.py). The development split contains 418 passages, 16,908 positions and 586 questions. The reserve contains 1,675 passages in 1,670 groups with 63,673 positions and 2,362 questions. Neither contains a 24-piece run from the 32,768-piece cased calibration stream. That check says little about very short passages. There are 82 and 355 passages shorter than 24 pieces respectively.

The median source lengths are just 33 and 34 positions. The 32-byte header alone would dominate several examples, and no individual passage can supply a 224-word answer view. Test grouping natural statements into a single paid document. Keep related sources together, count the separators, fit without source boundaries or questions, and supply no free map from question to location. Every answer must be located in the full reconstructed sequence. The individual contexts still have no demonstrated long-range dependency. Any across-context composition test needs its own ground truth.

## Paid collections

[Partition algorithm](relation_blocks.py) · [Manifest of hashes and lengths](relation-blocks.json)

Preserve the order of the first appearance of each group. Place all the passages belonging to that group together in their original order. Separate passages by two newlines. Using passage lengths plus two estimated positions per separator, round the document count to the nearest whole multiple of one document per 1,280 positions. Minimize the sum of squared deviations from 1,280 with no more than 1,380 estimated positions in any collection. Use the actual retokenized sequence after assembly. Each original passage appears exactly once. Pay for every boundary in the same representation as every other position. Offset the annotations for the grader only. No table of positions or source-specific prompts enters reconstruction.

| Split | Records | Ordered positions | Min to max | UTF-8 bytes | Questions | Total at 2,048 B |
|---|---:|---:|---:|---:|---:|---:|
| Development | 14 | 17,716 | 1,232 to 1,292 | 67,812 | 586 | 28,672 B |
| Reserved | 52 | 66,919 | 1,262 to 1,313 | 258,726 | 2,362 | 106,496 B |

Every collection supplies enough text for a 224-word window. That window can cross passage boundaries and include unrelated material. Require the answer in its annotated source, using the order in the assembled text. Independently write every collection. Resample whole collections, since an error in one region can affect another answer in the same record. Do not equate 2,362 questions with independent samples.

## Training separation

The proposed context model uses only [262,144 NewsQA positions](relation-news.json) in the order of the public MRQA file. The last of 381 contexts is truncated. The [filter](relation_news.py) checks for exact normalized matches and overlaps of 24 cased positions or 16 words with DROP or RelationExtraction. None of the first 381 unique contexts was excluded. The 32,768 positions of the previous calibration are the prefix of this stream. No question, reference answer or evaluation passage trains the model. The ordering test concerns overlap with this calibration. It cannot establish the training history of the public language model.
