# Can we compress the trajectory of contextual embeddings?

**Gate 1 · New target after the initial attention and wording studies.** The object to reconstruct is now the post-attention hidden state along text position. The new proposal is to use self-attention in the derivative. The first experiment here tests a prerequisite for certain approximations. It does not evaluate an integration rule or train a solver.

## Position, context and scale

For wordpieces $i=0,\ldots,N-1$ let $x_i=(i+1/2)/N$ and $H_i\in\mathbb R^{384}$ be the frozen final hidden vector from the [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). For the four [earlier books](WORDS.md), use the existing half-precision targets. Each vector was contextualized within its original passage, up to 96 wordpieces. Flatten all passages of a book in reading order. Keep special tokens out. No teacher has attended across the entire book in forming these vectors. A decoder may couple the positions globally. Distinguish the two kinds of context.

Define the target at an arbitrary position $x\in[0,1]$ as the piecewise-linear interpolation between the centers, with constant extension on the exterior half-cells. Only centers have independently observed embeddings. An alternative scale query at a span returns the average of its discrete vectors. The embedding of a summary is not defined by this average. We would need an independent semantic test of any such interpretation.

## How smooth is this domain?

Remove the book mean first. Report its energy separately. The discrete cosine basis for the center grid is

$$ v_{ik}=\sqrt{(2-\mathbf1_{k=0})/N}\cos(\pi k x_i),\quad 0\le k < N. $$

For a fixed $K$, the best function with only the first $K$ basis vectors, with **any** coefficients, has squared error exactly $\sum_{k\ge K}\|v_k^\top H\|_2^2$. The orthonormal basis splits the residual into the omitted components plus the squared coefficient errors on retained modes. The latter vanish under projection. Report the fraction of centered energy retained with 1%, 5%, 10%, 25%, 50%, 75% and 90% of the nonconstant modes, rounding down. Also report the minimum fraction required for 50%, 90% and 99% of centered energy. Under a random permutation the expected fraction is $(K-1)/(N-1)$. The expected row Gram matrix of a randomly permuted centered array has common diagonal $E/N$, common off-diagonal $-E/[N(N-1)]$ and $E=\sum_i\|H_i-\bar H\|^2$. Therefore each unit-length zero-mean mode has expected energy $E/(N-1)$.

For another measure, compare mean adjacent squared distance against its random-order expectation $2E/(N-1)$, by expanding the distance between two uniformly drawn distinct positions. At widths 4, 16, 64 and 256, compute the energy explained by averaging nonoverlapping blocks including any last partial block. Report the same expectation with $K$ equal to the number of blocks. Also report the fraction of the *centered* signal explained by a low-frequency expansion small enough to fit 8% of source bytes even if each of the 384 coefficients per frequency cost only one bit and there were no metadata costs. The free-real projection gives a favorable upper limit for that particular full-width truncation.

## Separating sources of variation

Measure the full trajectory, the existing task-directed 24-channel projection and the residual after subtracting the within-book centroid of each wordpiece type from the 384-channel state. This last analysis uses the identities in the **evaluator only**. Orthogonality of group means and deviations exactly separates the observed between-type and within-type sums of squares. Report the number of singleton positions. The split is descriptive. Singletons have zero residual by definition, rare words create optimistic estimates of the type effect, and residuals include passage position and encoder artifacts. A variant uses centroids learned from the two training books and substitutes their overall mean for unseen types on the other two. This avoids fitting a separate center to the scored positions, while using identities only for this diagnostic. None of the per-type centroids belongs to a deployed equation.

The trajectory can be rough even though its domain has dimension one. These projection bounds apply to predetermined linear low-frequency spaces. They do not upper-bound nonlinear fields, learned coordinates, adaptive representations or semantic fidelity. No claim about the ability of a learned solver follows from a change of basis.
