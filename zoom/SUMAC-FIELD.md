# Solve a question-conditioned diffusion over neighboring words

[Main comparison](SUMAC.md) · [Reader attention and local coupling](evidence/JUNCTION.md)

Use separate groups of channels. In one group the shared encoder produces token evidence $u_i$, a strictly positive token mass $m_i$ on active positions, and strengths $\lambda_b\ge 0$ for nested partitions. The partitions are singletons, consecutive groups of 4 tokens, groups of 16, groups of 64, then the entire passage. Intersect each with the actual token positions. Padding has no mass, no features and no output. The same formula works if some partitions coincide. A token here is a WordPiece. Never infer a character address from a pooled word group.

## The flow

Let $P_b$ be the weighted conditional mean within each cell under masses $m$. Let $P_0=I$. Minimize the following energy using the gradient in the mass metric.

$$
\frac12\|z-u\|_m^2+\frac12\sum_{b=1}^{B}\lambda_b\|z-P_b z\|_m^2.
$$

Start from $z(0)=u$. The derivative is $u-z-\sum_b\lambda_b(I-P_b)z$. Compute the equilibrium directly using nested means. Use the same evidence, strengths and projection code in a model trained with a single simultaneous gradient update at step size $1/(1+\sum_b\lambda_b)$. Give the direct model independently learned, unconstrained-in-order detail gains in $(0,1)$, using the same number of coefficients and multiplications. Train all three independently with the same seed. The direct family can express every fixed equilibrium gain vector up to limits. Superiority, if any, would be evidence about inductive bias and optimization.

## Verification

On generated problems with partial terminal cells, uneven masses and repeated levels, compare the closed form to a direct dense linear solve, the single update to the differential equation, and finite time to independent spectral evolution. Check conservation, existence, convergence, the contribution of every resolution, masking, mass scaling and precision after deployment. Use a fitting objective with human addresses, teacher distributions and a source comparison. Downstream request rules will be frozen separately. Preserve the controls and all failed transfers. Exclude no question solely because an interval is absent.
