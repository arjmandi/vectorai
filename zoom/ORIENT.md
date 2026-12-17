# Can we turn the attention of a chapter into a small, continuously queryable memory?

[Source vectors](VOICE.md) · [Reader test](CHAPTER_RETRIEVAL.md) · [Learned attention](THEORY.md#745-how-a-change-in-attention-moves-a-chapters-direction) · [Earlier attention reconstruction](TANGENTS.md)

## The user operation

Given a description of a scene and a book, find a chapter to reopen. The user can vary how strongly to trust the writer's estimate of importance. At zero every word has the same initial attention. At one the reader uses the fitted attention. Above one the same estimate becomes more concentrated. Allow any real setting from zero through four. Treat the setting, the numerical precision and the amount of visible text as three distinct controls.

Let $u_i$ be a normalized BGE vector for source unit $i$, $c_i$ its word count and $\ell_i$ the trained adjustment in $[-3,3]$. A chapter responds at setting $t$ with the direction of
$$
 f(t)=\sum_i c_i e^{t\ell_i}u_i .
$$
A query supplies its own unit vector $z$. The reader compares the cosines with all chapter directions in the requested book. For this test use the [same BGE encoder](https://huggingface.co/BAAI/bge-small-en-v1.5) on the descriptions after the independent writer has committed the displays for the split. These are new queries to a model trained on other books. The first target is agreement with the full formula at the requested setting. The second is identifying the actual chapter. An exact computation can return the wrong chapter.

## Proposed representation

Turn the attention into a linear system of vector moments. Store a short orthogonal basis for the trajectory, its small matrix of coefficients and the lengths and inner products needed to bound what is missing. Compute the trajectory basis from a fixed grid of 33 settings including both ends using just the source. Store 24 Chebyshev moments through their projection and a symmetric Gram table. The proposed limit is six basis vectors per chapter with a maximum storage allowance equal to eight binary64 vectors of length 384. Count all chapter-specific numeric payloads including the table, coefficients, scales and basis. Keep a version with more terms and directions only as an explicitly costed comparison. The raw reference uses the original binary16 representations, costs and fitted adjustments.

At read time estimate a cosine interval after each new basis vector. Discard a chapter only if its upper endpoint is below the best lower endpoint. If one remains, report its identity as resolved. At the limit return a provisional numerical ranking and mark any unresolved comparisons. Report a separate option paying for an exact comparison on the remaining candidates and accounting for continued access to the full records. Use unrounded double calculations with a numerical allowance and check every interval. The mathematical guarantee in real arithmetic does not imply a machine-checked proof of every double operation.

## Controls

1. Reopen all original vectors and compute the normalized direction directly.
2. Keep one fixed vector per chapter at $t=0$ or $t=1$. At an individually fixed setting an exact direction can always be cached. Quantify how often the best chapter actually changes and whether varying this control improves identification.
3. At the same storage ceiling, sample the unnormalized function at Chebyshev nodes and interpolate. Compare also to interpolating unit directions directly. Give the unnormalized method a derivative-based error bound with the actual chapter range. Use exact normalization after interpolation. Record approximate answers as well as certifications.
4. Truncate the moment system without the learned trajectory projection. Compare a cheaper geometric bound that does not retain inner products with the current Gram table. Contrast fixed depths and the progressive calculation. Distinguish fewer 384-dimensional projections from faster elapsed service.

## Evaluation

Use the 19 validation books to check execution, then the 15 test books. Keep every available description. Use the same frozen policy on both, no numerical choices by test outcomes. The single primary request per description uses a deterministic pseudorandom setting in $[0,4]$ independent of the words, assigned by a hash of the split, book ID and the description's ordinals. Keep this setting for all competing methods. The proposed target is at least 99% of those test requests resolved without the original vectors, no false certifications and at most half the vector projections of a fixed six-per-chapter query. Report paired uncertainty by book and distribution of depths. Also report identification and reversals at $t=0, 1/8, 1/4, 1/2, 1, 2, 3, 4$ with the same weighting by chapter and book as before. All repeated settings of a single query still count as one description.

Do not claim a full service speedup from this experiment. Charge for the BGE writer and query encoder separately. Include preparation of each compact memory, serialized size, the cost of reopening and raw-vector dependence. The score record can neither recover the words of a chapter nor generate an account of it. Exact text still requires a source edition and committed addresses.
