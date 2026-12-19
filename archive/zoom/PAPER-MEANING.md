# Does the apparent advantage depend on exact words?

[Decision review](../REVIEW.md) · [Frozen choices and corrected outputs](PAPER-TRACE.md) · [Existing similarity measure](experiments/article_cosine.py)

**Exploratory sensitivity check after the lexical audit.** A 112-word advantage over a local generation model was concentrated in 32 of 96 papers whose reference contributions repeat the wording of the original text extensively. This motivates an additional check of reference similarity, not another selection of answers. Keep all 96, both prompts and all 288 replies per method.

## What stays fixed

Use the approved decisions, source bytes, exact same corrected continuations and whitespace caps as in [the intervention](PAPER-TRACE.md). Test the selected nested graph reader, its selected direct control and the single degree-normalized update on the same weights. Include both original prompts for Qwen. No additional training, prompts, answer selection, rewrites, retrieval or new test cases. Validate the choice and score hashes and recheck all lexical scores. Reuse the previously frozen [all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) and the existing encoder's pooling rule. This evaluator did not train or rank these quotations.

## What changes

Use the cosine of the normalized 384-dimensional representation of the answer and its reference. The three targets still differ in style and content. Encode all words with consecutive chunks of at most 254 model tokens plus two special tokens. Add all nonpadding final states and normalize once, as in the earlier study. Compare against both preexisting selected and direct scores on every paper, tolerance 0.00005. Repeat with a different processing order and padding, under the same tolerance. Audit any changed ranking. Validate all source intervals and the corrected generator against sealed scores before evaluating.

A longer answer could include more common scientific wording. As a sensitivity check, rank the true reference against the 95 other same-level references. Report unique top-one identification (ties are misses), mean reciprocal rank with adverse ties, and the difference from the nearest wrong reference. Repeat using the subset of competitors with the same treatment of the contributions label. Provide raw similarities, scores and ranks in a numerical replay panel without raw text or embedding vectors. Do not select different references for different readers. Reference identification is an intentionally easy check for topic information. It cannot certify faithful details.

## Comparisons

The primary comparison is average cosine over the three levels for the selected reader minus Qwen's length-directed request. Separate the contrast with one weighted update from the remaining difference to Qwen. Also report selected against direct and Qwen's first prompt, both direct controls against both prompts, and all comparisons at each width. Repeat inside the two groups defined by the exact eight-token criterion at 112 words. Report group sizes and the overlap with the dataset source tags.

Use 10,000 paired paper resamples with all widths kept together. Include pointwise and common-radius simultaneous intervals over widths for each comparison. Hold the reference collection fixed during resampling when evaluating identification. No pooling with the other 948 primary papers, no comparison with published BERTScore or a claim of semantic equivalence, truth, safety, human preference or general model superiority. This test is specific to the fixed outputs and evaluator.
