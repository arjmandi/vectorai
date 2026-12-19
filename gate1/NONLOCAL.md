# Can attention dynamics reconstruct a book of contextual embeddings?

**Gate 1 · Exact softmax interaction · 19 December 2026 UTC**

Use the user's nonlocal equation as the model to fit. The supplied formula ends after a minus sign. In this experiment the missing term is assumed to be $-u$. All conclusions depending on that choice are conditional on unit damping. The parameter $t$ is internal depth, $x$ is position and the endpoint is a contextual embedding or a specified projection of one. The fitted book is the equation's coefficient and initial-condition record. Solving an inverse problem is still required.

## Normalization and input

For $\Omega=[0,1]$ with normalized Lebesgue measure, $u(x,t)\in\mathbb R^m$, $Q,K\in\mathbb R^{d\times m}$, $V\in\mathbb R^{m\times m}$, and the same weights throughout the evolution, let

$$
\begin{aligned}
\ell(x,y,t)&=(Qu(x,t))^\top Ku(y,t)/\sqrt d,\\
p_x(y,t)&=\frac{\exp \ell(x,y,t)}{\int_\Omega\exp\ell(x,r,t)\,dr},\\
\partial_t u(x,t)&=V\int_\Omega p_x(y,t)u(y,t)\,dy-u(x,t),\\
u(x,0)&=g_\theta(x),\qquad \widehat H(x)=R u(x,1)+b.
\end{aligned}
$$

There are no spatial derivatives or boundary values to specify. $g_\theta$ must be a computable initial function. An uncharged table of embeddings here would already contain the answer. Count all text-dependent parameters, including those defining $g_\theta,Q,K,V,R,b$. Identify any fixed public assets separately. Raw token identities and original keys and values are forbidden at the reader. Queries, keys and values computed from the evolving state exist only during the evaluation.

On $N$ equal-mass centers $x_i=(i+1/2)/N$, the quadrature factors cancel between numerator and denominator. With states in rows this gives

$$
\dot U=A(U) U V^\top-U,\qquad
A(U)=\mathrm{softmax}_{\mathrm{row}}\left[(UQ^\top)(UK^\top)^\top/\sqrt d\right].
$$

This finite particle system is an exact model for the empirical grid. It is also a quadrature approximation to the continuum formulation. Scores on $N$ centers are evidence about the former. For a new position, the same time-dependent population can drive an additional query trajectory initialized at $g_\theta(x)$ with zero mass. Such a read does not require the teacher's embeddings. It may still require evolving the population. Refinement of either grid or time steps is outside this Gate 1 study. At intermediate positions only a chosen interpolation convention exists for the reference [trajectory](POSITION.md).

The interpretation follows work on [self-attention as a particle system](https://arxiv.org/abs/2305.05465) and [continuum attention](https://arxiv.org/abs/2406.06486). Those papers do not supply a text-compression result for this equation. A finite residual update suggests a discretization, but a pretrained Transformer's different layers, feed-forward blocks, masking and normalization cannot simply be removed while asserting that the continuous model is identical.

## What follows mathematically

**1. Existence and uniqueness.** For continuous $g_\theta$, work in the space of continuous vector-valued functions with the sup norm. On a ball of radius $M$, put $a=\|Q\|\|K\|/\sqrt d$. The logit map is $2aM$-Lipschitz. Normalizing the exponential maps a logit perturbation $r$ to the density derivative $p(r-\mathbb E_p r)$, bounded in $L^1$ by $2\|r\|_\infty$. Integrating along the segment between logits gives a Lipschitz bound of $1+\|V\|(1+4aM^2)$ for the field on this ball. Local uniqueness follows by the Picard iteration. The variation-of-constants formula gives

$$
\|u(t)\|_\infty\le e^{-t}\|g_\theta\|_\infty+
\int_0^t e^{s-t}\|V\|\|u(s)\|_\infty\,ds
\le e^{(\|V\|-1)t}\|g_\theta\|_\infty.
$$

There is no finite-time blowup for finite coefficients. The same proof covers the empirical system. This is a forward guarantee. Inverse parameters need not be unique.

**2. Genuine coupling and a certificate against a pure gradient field.** At the zero state all weights are uniform and the bilinear logits have zero first derivative. The Jacobian block from site $j$ to $i$ there is $V/N-\mathbf1_{i=j}I$. For $N>1$ and nonzero $V$, some perturbation at any site affects the derivative of every other site. If $V\ne V^\top$, the full Jacobian at zero is nonsymmetric and the state field cannot be a Euclidean gradient on the whole state space. This certificate can be checked on the actual rounded matrices. It is sufficient. There may be other nonsymmetric cases away from zero. The gradient condition concerns the evolving **state**, not the map from a separate query to an output.

**3. Where the order of the book must enter.** For a permutation matrix $\Pi$, $A(\Pi U)=\Pi A(U)\Pi^\top$. Hence permuting the initial conditions permutes the endpoint by exactly the same permutation. If any two positions have identical initial states, exchanging them fixes the initial conditions. By uniqueness their states remain identical at every depth. A constant initial condition $c$ gives the explicit solution $e^{(V-I)t}c$ at every position, even for nonsymmetric $V$ and nonzero queries and keys. More generally, $Q^\top K=0$ makes all attention uniform. The mean evolves by $V-I$ and the deviations decay as $e^{-t}$. A nontrivial, position-dependent initial function is necessary for this form of the model to retain order. A nonzero antisymmetric part alone cannot prove the absence of a shortcut.

**4. A quantitative limit on creating detail.** At a fixed time, hold the population constant and regard its weighted mean as a function $m_t(w)$ of the state at a querying site. Its derivative is

$$
D m_t(w)=\operatorname{Cov}_{p(w,t)}[u]\,K^\top Q/\sqrt d.
$$

This follows by differentiating the numerator and denominator together. If the population norm is bounded by $M(t)$, the covariance has operator norm at most $M(t)^2$. Subtract the equations at any two positions and bound the instantaneous rate of change of their distance to obtain

$$
\|u(x,t)-u(y,t)\|\le \|g_\theta(x)-g_\theta(y)\|
\exp\left[\int_0^t (\|V\|aM(s)^2-1)\,ds\right].
$$

When the exponent is negative, differences shrink under this bound. With a Lipschitz input the same factor bounds the endpoint's spatial Lipschitz constant relative to the input's. Large coefficients can make the bound vacuous. To diagnose actual behavior measure attention changes, spread and sensitivity of the fitted systems. Neither increasing spatial resolution nor solving this field more accurately can disambiguate identical initial states.

**5. A testable obstruction to recovering word differences.** For targets $H_i$, writing $L$ for the factor above at time one times $\|R\|$, the triangle inequality gives

$$
\|H_i-\widehat H_i\|+\|H_j-\widehat H_j\|
\ge (\|H_i-H_j\|-L\|g_i-g_j\|)_+ .
$$

For any disjoint pairs, sum half the squared right sides for a lower bound on total squared reconstruction error. When many unlike words share, or nearly share, a smooth starting state and the dynamics are contractive, the initial function is an immediate bottleneck. This statement concerns the chosen equation. It is not a universal bound on other codecs.

## What would show that evolving attention matters?

First evaluate the complete model against **separately refitted** systems with their attention frozen at the starting state, removed or replaced by a single direct attention map. Charge all weights. Preserve earlier strong quantization and direct baselines, plus a no-text prior and the raw-state decoder. Then intervene on the same weights to measure whether the changing attention affects the predictions. A poor result after deleting a fitted term alone cannot establish that the term was useful, since a refitted competitor might do equally well. Record-specific dependence, reconstruction and meaning are separate requirements.

A kernel or factorized approximation to normalized attention would be another architecture. For the main comparison use the full softmax over the declared population. Never equate a passage with a token, a projected trajectory with the original 384 channels, or smoothness of a storage code with semantic zoom. Nothing in this study assumes that a nonlocal update can be evaluated cheaply for just one position.
