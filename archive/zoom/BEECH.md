# Can we decode an exact expected overlap without an index of all quotations?

[Earlier decision and timing](evidence/PLUM.md) · [Sharper tests](evidence/LIME.md)

The original expected word calculation spent most of its time constructing and grouping all candidate intervals. It took more than forty seconds to index 2,020 passages. The short answer recovered by the more complex decision was seldom better than the ordinary maximum. Even a large saving in the last step will be of limited use unless the earlier work can be removed.

## Representation

Keep the same original paragraphs, offsets and allowed actions. Split at safe spaces in gaps between consecutive wordpieces. For each block keep its normalized words, the prefixes and suffixes that a question can expose and the internal cuts that have both endpoints in the same block. A phrase across several blocks is a suffix, a stretch of whole blocks and a prefix. It can be recovered without a table of every multiblock phrase.

Check the representation against direct normalization of every eligible slice, preserving order and repeated terms, before the time comparison. For languages or tokenizers without useful gaps, measure the worst case as well. A small index is not a general consequence of a wordpiece limit. Count every array used by the compiled decision. Give a separate measurement for generating those arrays from the source.

## Frozen comparison

Use the five readers of the earlier experiment, the previously selected temperatures for expected **word** overlap, and exactly the same paragraph per question. First use the pilot, then the 2,048 questions from the second development group. This reuses the scores. It cannot change their quality. Compare the new compiled probability calculation to the earlier binary64 calculation at 64, 4,096 and 33,554,432 units. Record every disagreement in allocated integer mass and in returned coordinates. Check ties with enumeration and the earlier code. Do not equate implementations with different probability laws even if the answer agrees.

Start the primary time comparison at the same endpoint scores as before and end with wordpiece addresses. Use 33,554,432 units. Keep the stream of candidates in the original order. Ask whether the **original endpoint mode** itself maximizes expected word overlap. It wins the address tie if its score is maximal. Use progressively more information in this order.

1. Return the original maximum with a new compiled implementation. It needs no normalization index.
2. Compute the exact field and score every allowable interval on the compact index, including intervals with zero probability.
3. First test just the probability of the single highest-scoring interval and its normalized length. If the bound fails, use the full calculation.
4. Also account for the actual mass on its normalized bag and the remaining length distribution.
5. Also count how much overlap the proposed bag shares with each possible answer. This is the **primary** adaptive test.
6. Also use the identities of the overlapping occurrences.
7. Also test optimality on the unrestricted vocabulary before requiring the best interval on the actual source.

The proposal is fixed even if pooling repeated words would change the modal bag. The last three methods use successively stronger tests of the same decision. Use the best legal interval calculated by full comparison in every inconclusive case. When the original proposal is empty after normalization, skip the proofs. Report measured cost and success rates for all methods. Include a direct comparison with the earlier grouping method at the same resolution.

## Timing

Use one numerical thread. Perform a small exercise before measurements. Build the word index once for all 2,020 paragraphs and charge it once for a first delivery. Time five shuffled orders of all methods. Each order handles all 10,240 score sets. Include every step from the endpoint scores to the selected addresses. Exclude compilation, initial model reading, checks against saved results, source rendering and answer grading. Report the median and range, with separate first-use and repeated-use comparisons. The targets are a twentyfold reduction in preparation and a twofold reduction in decoding cost against the earlier exact histogram method. Report the comparison with the new full enumeration and compiled endpoint maximum separately to identify what the proof contributes.

The qualification requires agreement with the earlier outputs on the stated distribution. A gain in this study concerns decoding only. It cannot supply fresh answer evidence, recover unavailable context or demonstrate a speedup for the neural model.
