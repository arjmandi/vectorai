# Can we bound a velocity table without specifying a largest grid?

[Resolution test](GRID-LIMIT.md) · [Equation](../bookfield/src/attention_flow.py) · [Coefficient generator](../bookfield/src/field.py)

## What is held fixed?

For each of 8,193 logit gaps, take the nine stored coefficients returned by the trained network as fixed real values. Use $P(z)=\sum_{j=0}^8 c_j T_j(z)$ with Chebyshev polynomials on $[-1,1]$. The known velocity uses $c_0=d/16$, $c_2=-d/16$, and all other coefficients zero. Keep 16 classical Runge–Kutta steps from zero, evaluation arguments clipped to $[-1,1]$, states projected to $[0,1]$ after every step, and the original mass conversion. Clipping is nonexpansive.

Consider **every** piecewise linear interpolation including both endpoints whose largest interval width is at most $1/128$. In particular this covers every integer uniform resolution $r\ge257$. Allow each returned stage velocity to deviate from the exact interpolant by up to

$$
\eta=2^{-18}\sum_j|c_j|+2^{-34}.
$$

Allow a further additive perturbation of at most $2^{-36}$ to the unprojected result of every complete step and to the final mass, clipped to $[0,1]$. The error-free case and the case of exact polynomial evaluation are included. These are explicit tolerances for a family of numerical operations. The proof does not assume every possible floating-point implementation meets them. Check the actual earlier tables and new test sizes against the enclosure directly.

## Interpolation

The identity $T_j(\cos\theta)=\cos(j\theta)$ gives $\|T_j\|_\infty\le1$. For $j>0$, $T'_j(\cos\theta)=j\sin(j\theta)/\sin\theta$. Expanding the sine quotient as the sum of $j$ unit phasors with exponents $j-1,j-3,\ldots,1-j$ gives a nonnegative sum of cosines on grouping opposite exponents. Thus $\|T'_j\|_\infty\le j^2$. Differentiating that cosine sum as Chebyshev polynomials and applying the first bound gives $\|T''_j\|_\infty\le j\sum_{k=0}^{j-1}(j-1-2k)^2=j^2(j^2-1)/3$.

Use $L=\sum |c_j|j^2$ for the velocity Lipschitz bound and retain the sign of the constant term $4c_2$ in $P''$. Write $H=\sum_{j>2}|c_j|j^2(j^2-1)/3$. If $I$ linearly interpolates $P$ between $a$ and $b$, the two-node interpolation remainder gives

$$
I(z)-P(z)=\tfrac12(z-a)(b-z)P''(\xi)
\in 2^{-17}[\min(0,4c_2-H),\max(0,4c_2+H)].
$$

Here $(b-a)^2/8\le 2^{-17}$. Enlarge by $[-\eta,\eta]$. Every admissible velocity at every stage can be replaced by evaluating $P$ and adding a scalar from this interval. Let the four scalars vary independently. This relaxation permits more than one real grid can do.

## Propagating the perturbation

Fix the four additive stage errors and the final additive step error for one step. If two starting inputs differ by $D>0$, the four stage-velocity differences in absolute value are bounded in turn by $LD$ times

$$
1,\quad 1+v/2,\quad 1+v/2+v^2/4,\quad 1+v+v^2/2+v^3/4,
\qquad v=L/16.
$$

The difference in the two increments is at most $D(v+v^2/2+v^3/6+v^4/24)$. The code checks $L\le10$ in every gap bin. At $v=10/16$ the factor is below one. Thus the fixed-error step before projection is increasing, and after projection is nondecreasing. To enclose an input interval it suffices to propagate its two endpoints with outward interval arithmetic over the four errors. This argument avoids treating the starting point in the increment as independent of the starting point to which it is added. No assumption of monotonicity of the trained polynomial or independence in the probability sense is needed.

After step 16, $((1-z)/(1+z))^4$ decreases on $[0,1]$. Evaluate the upper state endpoint for the lower mass, and conversely. Interpolating two gap bins with fixed nonnegative weights preserves the mass bounds. A denser grid can reduce spatial interpolation error. It leaves the polynomial, gap bins and the time-stepping rule unchanged.

## From bounded mass to possible winners

Hold the computed query logits, values and decoded passage directions fixed. For mass bounds $0\le l_i\le w_i\le u_i$ require $\sum l_i>0$. Bound each component of $\sum_i w_i v_i$ by taking lower or upper masses according to the sign of that component. Divide the resulting interval by the positive interval for $\sum_iw_i$. Average the intervals over tokens and concatenate heads in the original order.

To rank packed addresses, let $q$ denote the resulting question mean, and $b_j$ the stored rotation times the normalized, decoded address of paragraph $j$. For any fixed vector $c$ the order of the scores $q^\top(b_j-c)$ is identical to the order of the original cosines. We subtracted the same number and removed a positive common divisor. Compute score intervals $[l'_j,u'_j]$ and let $t$ be the third-largest $l'_j$. When $u'_j<t$, at least three other paragraphs strictly outrank $j$. Thus every possible first-three set lies in **$\{j:u'_j\ge t\}$**, including ties. No source annotations are needed to construct the set.

For the narrow intervals use outward-rounded endpoints for elementwise arithmetic. For a contraction of length at most 4,096 allow absolute error at most $2^{-38}(1+\sum |a_i b_i|)$ on each binary64 dot product or sum, including batched matrix products. This bound allows more error than a conventional nearest-rounded accumulation. Under the standard model each term is affected by at most $2n$ roundings, with relative bound $(2n)2^{-53}/(1-2n\,2^{-53})<2^{-39}$ at these lengths. The additive guard covers errors near zero. Recheck computed ranges against both the actual scores and the chosen sets on every sampled fine grid. Record the proof for this numerical contract separately from the tests of actual machine behavior.

Crossing an upper bound with a correct paragraph gives a *possibility*, not a successful prediction. Credit every such possibility to the fine-grid reader, and take its union with every measured coarser success, including the direct action as a separate competitor. Even this reader with the answer key cannot recover evidence outside that union. If the bound is too loose to distinguish the reader from a simpler alternative, report the inconclusive result.
