# Can an exact quotation fail the evidence test?

[Evaluation plan](WISTERIA.md) · [Frozen scores](results/wisteria_scores.csv) · [Scoring code being examined](https://github.com/TencentCloudADP/hichunk/blob/e0b258ed04038ff47cd434054e0391a7a57af88a/eval.py#L94-L97)

This is a **post hoc diagnosis**. On the full reader's 3,000 contexts of 4,096 tokens, 820 contained the unmodified lowercase evidence inside one source passage but failed the transformed test. Another 110 passed the transformed test without the exact phrase. Preserve both original measurements.

## Candidate cause

The evaluation code changes a period followed by a space into a period in the evidence item, then drops the period during English normalization. It does not apply the first change to the context here. In the sentence pair “They waited. Rain fell.” the reference can require the word “waitedrain”. This depends on how the input texts were prepared. A pipeline that already removes the space in the corpus may behave differently.

## Test

Use the identical eight frozen rankings as [before](WISTERIA.md), all 100 books, all six budgets and the same tokenizer. Require the exact same SHA-256 per book over all 1,440 returned texts. The only intervention is on the scorer. For each of the 144,000 contexts, apply the period replacement on neither side, on the evidence alone, in the returned context alone, and on both sides. Retain the same remaining transformations and the exact within-passage test. Check per-question removals and additions. In particular, calculate how many of the 820 disagreements disappear when the evidence-only period edit is removed. Separate normalization artifacts at a passage boundary. Distinguish the original panel from the corpus as processed for another publication.

Report paired whole-book intervals for the added field and the additional full model, with the original 10,000 resamples. A different definition of a hit cannot be chosen for better results. Include a stricter prefix comparator using only visible, complete source characters and preserve the original token charge. The [ACL paper](https://aclanthology.org/2026.acl-long.1372.pdf#page=13) also gives the mean size of a Gutenberg document, which helps check whether the input collection is identical.
