# Can source structure protect negation at a lower word cost?

[Guard definition](CARAWAY-SCOPE.md) · [Earlier counterfactual](evidence/GINKGO.md) · [Same-reader difference](evidence/OREGANO-ZOOM.md)

Exploratory follow-up, after finding that the extended cue inventory cost 166 of the paired short displays. Natural Questions supplies **all** long-answer candidates as part of the unmarked document. According to the [data specification](https://github.com/google-research-datasets/natural-questions/blob/master/README.md#long-answer-candidates) and [original paper](https://aclanthology.org/Q19-1026/), candidates derive from HTML elements such as paragraphs, list items, tables and rows. A continuous stream of visible words can join text on opposite sides of element boundaries. A table row without terminal punctuation can become part of a long protected interval that includes unrelated prose. The hypothesis is that some of the loss comes from this flattening operation.

No candidate is selected by the human annotation in the policies below. All structural cuts must be between different source tokens and the interval must be nonempty after removal of HTML. Use every eligible beginning and end, including nested elements in the all-block condition. Keep all original punctuation boundaries and all source-token indivisibility constraints. Use the same immutable prefix of original token positions and the entire field of words for all queries.

## Frozen protections

Use seven guards in the following order.

1. The earlier original cue rule.
2. The current wider rule. This remains the primary **acceptance** condition.
3. Add only top-level structural edges to the wider segmentation.
4. Add all structural edges to the wider segmentation.
5. The intersection of the preceding all-edge rule with the original cue rule. Require every cut to be legal under both.
6. **Conservative structural rule.** Intersect the all-edge rule with the following protection on the entire older sentence. Keep every original cue, every separated contraction caught by the wider guard, and the extra exclusions and stop words. Withhold permission to split any such older sentence even at a block boundary. This is the primary new contrast.
7. Also add the same conservative protection to the top-level segmentation alone.

Never use a structural cut inside a separated negative contraction. Protected sentences under a segmentation must always be visible in full whenever any of their words is visible. The conservative condition preserves the older cue guard and the additional hard markers. It can split some older wide intervals, for example across a paragraph break near a contrast marker. Report that divergence. It cannot certify meaning, change the acceptance guard, or establish that a previous overextended sentence contained an irrelevant exception. A cut at a row can remove a header.

## First test

Without using grades, measure the visible positions, extra edges, hard markers, size of protected atoms, original wide restrictions released, and coverage of the original cue and hard rules on **every possible cut**. Bind the results to the page order and immutable source words. Test synthetic examples including separated contractions, repeated words, impossible broad closures, tokens split into words, adjacent candidates and nested blocks.

Then use the human answer key strictly as a ceiling. For each policy compute whether an entire literal alternative, complete human support, and both together from one annotation could fit with up to three runs. Also count feasible alternatives confined to any one of the 16 observed windows and to the present KAPOK proposal bank. Reconcile all historical limits where comparable. Include every question, paired estimates on normalized article titles, and both prior overlap groups. At least 10,000 resamples. Compare each guard to the unchanged wider rule. Report the extra **possible** cases relative to the 166, 106 and 55 literal hits lost by one earlier solver, without attributing those losses to the ceiling.

If the proposed rule has room to help, apply it with identical inputs and algorithms to both field and direct policies. Recount which prior boundaries and markers were omitted in the resulting displays. Keep the existing wide comparison and the new protection separate.
