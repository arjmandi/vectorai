# Can we recognize the right source by where the words meet?

[Failure of one address](evidence/IRIS.md) · [Earlier word comparisons](evidence/NEARBY.md) · [When a new source is useful](evidence/OVERTAKE.md)

## Address the hard cases before paying for an answer

On SQuAD the first predicted paragraph gave only 12.68 answer F1 on the hard group even after a full read. The eight-read comparator scored 42.26. A reader needs another way to compare addresses before deciding where to spend its budget.

We will give each question token its own learned search over document token positions. Use the existing frozen ninth-layer states of the question encoder and the stored paragraph encoder. This allows questions to vary after the text has been encoded. No cross-encoder answer can enter the new first stage. Project each side to 64 coordinates with a learned linear map, then normalize. Sum the maximum cosine similarity of each question token to any token of the paragraph, multiplied by a learned nonnegative importance. Include all actual wordpieces. Exclude padding and both special delimiters from the maximum. Keep negative maxima.

This is a local implementation of a weighted late interaction comparison. [ColBERT](https://arxiv.org/abs/2004.12832) encodes the two sides independently and uses token matches, and [PyLate](https://arxiv.org/abs/2508.03555) implements training and retrieval with this family of representations. [PACRR](https://aclanthology.org/D17-1110/) studies position information in a neural relevance scorer. Work on [testing CPU kernels](https://arxiv.org/abs/2612.13986) motivates verifying normalization, signs and padding in any timing comparison. The particular encoder, training data and index here are local. We make no priority or state-of-the-art claim.

## Training decision

Use the four existing training blocks `fit`, `spare`, `extra` and `stress`. Fit the token projections and the linear importance function. For each question take the correct paragraph, the highest ranked distinct alternative and a different random competitor from the original eight. These are training choices only. No reference answer words or offsets are needed. Train four passes of the same network on CPU. Keep the pass with the highest source accuracy when applied to the first 2,048 questions in `tune` with the actual eight-way comparison. Break ties by choosing the earlier model. The tuning block is subsequently available to fit the comparable source probability estimators.

The projection is deliberately trained without a proximity objective to give all downstream measurements a strong common input. The original source prior, existing locator, matches to individual question words, and contributions from groups of matches at nearby positions must be separately measurable. Evaluation will charge the extra storage and computation. Prediction improvements cannot be presented as faster inference.

## The new field

At each question token put a distribution over locations according to its similarities. Compare the chance that the locations of **two different question tokens** are close with what either a hard window or independent token matches can supply. Use a normalized exponential proximity kernel. The gradient should be a two-sided field driven by the other tokens' predicted locations. Computing it should not require visiting every pair of document positions. Check the derivative independently, including a one-token question and multiple matches at the same position. Specify all features and tests before the design grades.

The main outcome is ability to find the annotated source. In the new measurements use the same proposed documents, same late and hard definitions and separate development and adversarial panels. All are familiar. Test whether gains reach the actual returned answers and the decision about whether another read is worthwhile. An improved forecast alone is insufficient.
