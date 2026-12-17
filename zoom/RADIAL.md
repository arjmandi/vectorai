# Can a shared vocabulary carry the meaning needed to zoom?

[Previous search](evidence/GUTEN-RETRIEVAL.md) · [Position only](SPARSE.md) · [Faster contextual encoder](SPARSE-WRITE.md)

The earlier reader failed to retain enough evidence without book embeddings. There are two separate hypotheses.

1. A fixed table of learned word pieces plus exact position clues could replace the expensive contextual writer for these requests. A table cannot distinguish permutations having identical token counts inside every scored region.
2. Within a passage, integrating a field from that same table may distinguish those permutations when the relevant words are near one another. We must separate the benefit of local resolution from the benefit of the particular differential equation.

## External model and measurements

Use [Lattice retrieval](https://huggingface.co/erikkaum/lattice-retrieval/tree/0925206b12cddc454956c2fb3207a0285bf12701) at its full 1,024 dimensions. Its [published description](https://huggingface.co/blog/erikkaum/lattice-blog) gives a single learned lookup table and mean pooling. Load the 30,522 by 1,024 float32 table and its WordPiece tokenizer. Do not execute remote code, add boundary tokens, prepend a prompt or truncate. Compare by cosine, giving a zero vector zero score. Mean and sum give identical normalized vectors in real arithmetic for nonempty inputs.

Use the same unmarked GutenQA books, passage boundaries, child cores with halos, 24 fitting books, 16 validation books and 60 previously examined evaluation books. Tokenize each passage once. Assign all its word pieces to the corresponding original whitespace words using character offsets. Check child token IDs against independent tokenization on the entire collection. Rebuild dense normalized vectors at passage and child level as the direct static control. Also retain a second implementation using only token positions and norms, and verify its scores. Measure preparation and query work separately. Include vector precision, timing scope, memory and any disagreement in rankings.

## A field with a physical scale

Let $v_j$ be the sum of the learned piece vectors at word $j$. Within a single passage, extend the input by zero outside its endpoints. At width $t>0$ the unique decaying solution of
$$
 (1-t^2\partial_x^2)H_t(x)=2t\sum_j v_j\,\delta(x-j)
$$
is $H_t(x)=\sum_j e^{-|x-j|/t}v_j$. Score each integer word by the cosine of its vector and the current question. Retain the maximum in each child core, preferring the first word on ties. The direct competing law is a sum on $[x-r,x+r]$ in the same passage. For $r$ equal to 12, 32 and 80 choose $\rho=e^{-1/t}$ so the two kernels have the same effective sample size on the infinite line, $(\sum w)^2/\sum w^2=2r+1$. Boundaries and actual word contents still differ. The writer may store the six scalar norms per word. A fresh query needs the scalar product with each vocabulary type appearing in the book and two scalar passes per scale. Check scores and locations against direct high-dimensional evaluation and test boundary resets. No answer key, reader precedent or question collection affects this computation.

## Fixed comparisons

- Evaluate the static passage, best child and each single field directly. Also compute a direct static combination of passage and best-child similarities, and two-stage static plus passage BM25.
- **Plain** combines whole and best-child BM25 with their two static cosine counterparts. Use the core midpoint for both position estimates.
- **Near** adds the earlier term-pair field. Use its peak and the single-term location. This is the closest substitution for the contextual encoder.
- **Flat** and **wave** add the three corresponding local maxima to near. Keep the term-pair peak and use the medium local maximum as the alternate location. Keep mixed lexical and static field features separate. Also report the ranking of each local family with lexical and static inputs but without the earlier term-pair signal.

Use equal reciprocal-rank contributions with offset 8, both for the passage and for local signals within the book. Combine the two rankings and cover the best 20 distinct parents before completing to 32 slots as before. Use the same four systems without retuning them for individual metrics. Evaluate all individual and combined ranks at 1, 2, 5, 10 and 20, and coverage of the complete phrase's midpoint at the child level. Primary retrieval comparisons are wave against flat, wave against near, and near against the original dense fusion. Count gains and losses and report paired 95% percentile intervals over 10,000 resamples of the 60 books with seed 201235. Whole-collection scores are descriptive. No direct comparison with published numbers on other corpora is intended.

Prepare the full union of the four sets of observations for the offline choice, sharing only identical book, question, child and model inputs. No timing credit for this sharing in a live trial. Fix selection before computing validation views. The sample target remains 2,682 complete matches among 5,400 views, with the additional one-point tests against strong fixed alternatives. The engineering targets concern both warm reuse and a book receiving just 30 questions. A change to the meaning of the quality target must be reported separately.
