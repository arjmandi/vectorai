# A fixed cumulative budget for semantic zoom

The strongest rewrite on 256 reserve papers gained 0.294 ROUGE-L points while losing earlier source intervals. Does this survive if the reader pays for every distinct source sentence encountered? This is a separate follow-up. It cannot retroactively satisfy the original target.

With the previous SciZoom filters and order, skip the first 512 papers from 2025. Remove any duplicated IDs, normalized titles or normalized body digests relative to all prior splits, and take the next 512. The 2021 selection and audit splits remain for design. Use the existing writers. Include at least these controls.

- Greedy nested, the previous joint writer, independent full rewrites, and a rewrite whose first and middle views each have no more words than the new output.
- A forward reader that may drop the first sentence at the second step, but pays for every previously unseen source word and has at most 224 total.
- A last-view-first bank of 224 words. Reselect smaller displays within that bank using the same scoring model, with or without an early retention requirement.
- A learned progressive objective that prices the opportunity cost of an early commitment, with and without that cost.

Keep display caps at 48, 112 and 224 words, with at most one sentence at the first view. Record mean overlap at every level, mean new words, retracted evidence, literal slot retention and calibration of the numerical optimizer. No reference target is visible to an algorithm receiving a new paper. Tune the new writer on earlier papers, then use a fixed configuration. Cluster uncertainty by paper. The primary metric remains three-level mean ROUGE-L. Show numerical behavior of a normalized gradient solver and a direct optimizer for its dual. A matched challenge to a progressively displayed summary still needs human evaluation of meaning.

Every encountered sentence is counted once even if it is seen again. This is a model of *new text exposed*, not transmission size, inference calls, or time spent reading. There is no penalty for reordering, a cache hit on a previously seen sentence, or switching views in either direction. Report unrestricted rewrites on the original contract too.
