# Can we identify the bottleneck without changing the model?

[Nonlinear transfer](BOOK-ROOTS.md) · [Original fixed formula](../bookfield/src/field.py) · [Grid bound](BOOK-ROOTS-GRIDS.md)

This is a follow-up on familiar data. Record these contrasts before comparing the transferred nonlinear reader to the annotations. Use the same frozen inputs, graph, weights, title splits and full denominators. No new networks or new applications. This is about the **known** nonlinear score and what limits it. Keep the learned model and all primary results intact.

## Direct evaluation at the retrieval boundary

With a fixed book and question write $b_j$ for the standardized, clipped similarity at address $j$ and $e_{ij}$ for the four edges of candidate $i$. Use the actual positive weights stored in binary32, with sum at most one. Let $T_i(x)=\sum_j w_j\tanh(b_{e_{ij}}+0.45x)$. The equilibrium is $z_i=T_i(z_i)$. For every threshold $t$, the following tests are equivalent

$$
z_i \ge t \quad\Longleftrightarrow\quad T_i(t)\ge t .
$$

Indeed $T_i(x)-x$ decreases strictly because $0\le T_i'\le0.45$. Also $T_i$ maps the closed unit interval into itself. Thus, for any threshold strictly between the $k$th and next solution, sorting one vector of direct shifted similarities by $T_i(t)$ selects the same set. With a boundary tie use the stable address order at the common root. This is a characterization. It does **not** make $t$ available for free.

One shift is especially convenient, $u_i=T_i(1)$. By monotonicity $u_i\ge z_i$. By contraction $1-z_i\le(1-u_i)/(1-0.45)$, so $l_i=\max(-1,1-(1-u_i)/0.55)$ is a lower bound. If $l_i>0$, then for $x\ge z_i$ we have $T_i(x)\ge l_i$ and

$$
T_i'(x)=0.45\sum_j w_j(1-\tanh^2(b_{e_{ij}}+0.45x))
\le 0.45(1-T_i(x)^2)\le0.45(1-l_i^2)
$$

by weighted Cauchy-Schwarz, with missing mass at zero. Consequently $1-(1-u_i)/(1-0.45(1-l_i^2))$ is an improved lower bound. A candidate whose upper bound falls strictly below the $k$th largest lower bound cannot be in the first $k$. Keep ties. Computing $u_i$ needs only one tanh **per address**, since every incoming edge reuses that address's transformed score. Solve only the survivors by direct iteration. This projection is for ranking. It is not a reconstruction of every root. Record the work for $k=3$ and $32$, including all filtering and refinement. Check against all converged scores and stable selections. Keep any unresolved numerical ties visible. Report guarantees in exact arithmetic separately from finite-precision validation. A diagnostic operation count cannot establish a service speedup.

## Where is useful order lost?

1. Begin with the original packed cosine; check the same score after applying only the upper and lower clip, then apply the original learned neighborhood independently. Contrast direct unbounded linear weighting with clipped linear weighting. Compare clipped and unclipped single tanh updates at zero, at one, and their fixed points. Apply identical weights, edges and standardization throughout. Compare the full set of first-three choices with and without solving for the fixed point. Include historical packed, unpacked, linear, one-update, analytic, and generated results. Check that the input and existing order agree. Do not select a new winner.
2. Keep the outcome measures of [the primary protocol](BOOK-ROOTS-GRADE.md) for a fixed number of retrieved paragraphs. In particular evaluate finding any supporting paragraph in the first three and all sources in the first eight. Report separately the paired marginal effect of quantization, clipping, neighbors, saturation, iterating the update, replacing the equation with the learned solver and just applying the shared shift. Use the primary equal-title population and all requests, both four-source cuts and earlier four-book check. Report losses, gains and changes with the original denominators, and 10,000 paired title resamples with simultaneous intervals over the named contrasts. These paths can interact and depend on where each comparison is made.
3. No new tuning on old labels. Compute and seal rankings before joining annotations. Timing, performance outside this book set and the cost of the full service are different questions. Do not credit a single direct lookup with evaluating every field or comparing all methods at a common service quality.
