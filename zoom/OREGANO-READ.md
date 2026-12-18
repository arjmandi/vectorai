# Can learned exterior and internal roles recover complete lists?

[Training experiment](OREGANO.md) · [Reader with common scores](LUPINE-ANSWER.md) · [Earlier cap](evidence/CHICORY.md)

## Read all unmarked pages

Use the original per-block ALMOND inputs for each training, selection and evaluation question on the application panel. These are separate from neural training. Verify every original input hash, source coordinate, length and pad mask. Capture four role logits and eleven classification-token values, keeping every exact binary16 output, never a marked passage or answer. Repeat one block per source shard and compare every stored word and class measurement. Count changes to outer maxima versus the original neural scores. Hold all 887 selection and 7,830 evaluation cases. These panels were used in earlier experiments.

## Turn the measured values into answers

For a crop, normalize over complete sets with one through six parts and the outside state. Use the same first and last scores, intervening factors, count weights and 30-subword cap used by training. Retain the stricter whole-token masks at application. Verify direct enumeration on short sequences, ties, stable empty records and legality at original addresses. A word with no subword can be inside a citation. No start or last word can have zero subwords.

**Primary.** For the structured reader maximize the complete log score across the observed crops. Use one answer across the three widths. Use a single local posterior for the acceptance signal, normalized by the partition of the winning crop. When an answer is seen more than once, this decision uses its best witness. Classification across an entire page is distinct from a single-crop posterior. Report the miscalibration this can cause. No score or membership is transferred from another model. The same calculation with the direct reader is the matched comparison.

**Controls.** Also optimize over count first, limit to one span, select by per-crop normalized mass, use a crop location prior, and use only independent boundary and count observations. Include the same choices with both trained readers. Include raw log scores for abstention, a common verdict priority, and compare a physical pooling rule in a separate diagnostic. The matched direct arm gets the representation and full optimizer. A positive contribution from training through the field requires beating the direct arm. Before joining new references, fix precise rule details and locked controls, including strong prior decisions from LUPINE. Compare count selection separately from finding every boundary. Do not select the best primary on evaluation.

For the first test use the original all-question F1 with an independently selected threshold, raw literal matches and the conditional count of complete lists **before abstention**, and visible named pointers with the earlier wide guard, exact original spans and at most three excerpts. The list diagnostic must include all 198 eligible requests and also report gains per full denominator. Supply 10,000 paired normalized-title draws on the full panel, both overlap groups, reselected controls, and simultaneous checks at 48, 112 and 224 words. Use the same answer when evaluating displays. Test incidental visibility separately with actual nested layouts. A gain in one diagnostic cannot close a different goal.
