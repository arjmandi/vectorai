# Can there be an unseen improvement between two tested grids?

[Study before search](BOOK-ROOTS.md) · [Frozen velocity module](../bookfield/src/field.py)

This is the nonlinear equilibrium reader. The earlier [response bound](GRID-LIMIT-BOUND.md) concerned a different representation and integrator. Here each paragraph has a separate polynomial from the original diffusion model. Fix every float32 coefficient exactly as stored by that calculation and hold it fixed when changing resolution. The reference arithmetic below is real, including interpolation of nodal velocities. Separately report the actual legacy 33-node code and numerical verification. Measure the effect of resolution on the original reader's lenient target, any support in the top three.

## A uniform bound from one continuous calculation

For one curve let $P(x)=\sum_{j=0}^8 c_j T_j(x)$ be its velocity in the first-kind Chebyshev basis. Define $g(x)=x+P(x)$. The grid has $r$ equally spaced samples on $[-1,1]$ including both endpoints. Start at zero and make 16 applications of the linearly interpolated $g$, clipping to $[-1,1]$ after each step. This is equivalent to interpolating $P$ and adding the current state since linear interpolation reproduces the identity. The continuous version uses the polynomial without interpolation.

On this interval valid bounds on the magnitudes of the first and second derivatives of $g$ are

$$
L=|1+c_1|+\sum_{j=2}^8 j^2|c_j|,\qquad
M=\sum_{j=2}^8 \frac{j^2(j^2-1)}{3}|c_j|.
$$

Indeed $T'_j(\cos t)=j\sin(jt)/\sin t$. The finite geometric sum for the sine ratio is a sum of cosines of frequencies $j-1,j-3,\ldots,1-j$. This gives the first bound by continuity at the endpoints. Differentiating the resulting sum of first-kind polynomials gives a bound of $j$ times the sum of those squared frequencies, which equals $j^2(j^2-1)/3$.

The interpolation error on an interval of length $h$ is bounded by $Mh^2/8$, from the second derivative remainder. Clipping is nonexpansive. Each interpolant has Lipschitz constant at most $L$ by the mean value theorem. Let $S=\sum_{a=0}^{15} L^a$. Even when $L$ exceeds one this is a finite bound. If a target implementation makes a state update error bounded by $\eta$ per step and the reference continuous evaluation has per-step error at most $u$, then all its final scores for $r\ge n$ lie in the following closed interval around the reference score $z$,

$$
 z\ \pm\ S\left(\frac{M}{2(n-1)^2}+\eta+u\right).
$$

To see this, take the difference at the current states, bound the effect of moving the input by $L$ times the preceding difference, and add interpolation and per-update errors. Iterate from equal initial states. When comparing two versions of the **same grid**, the interpolation penalty drops out. The same-grid interval radius is $S(\eta+u)$. A bound on the update is a bound at a fixed state, before iterating.

## Numerical convention

Use $u=10^{-10}$ for our binary64 reference. Require all $|c_j|\le4$, finite inputs and tested explicit widths no greater than 65,537. For entries in the unit interval, the nodal-coordinate construction and angular basis use no table of precomputed approximations. The program evaluates the first-kind recurrence from $1,x$. With double unit roundoff $2^{-53}$ the following loose accounting suffices under round-to-nearest arithmetic.

* Each of the two constructed node coordinates differs from its exact value by at most $6\cdot2^{-53}$. Their weights are formed from $(x+1)(r-1)/2$. The absolute error in this scaled position is at most $4(r-1)2^{-53}$. If rounding chooses the neighboring cell, interpret this as moving the argument of a continuous piecewise linear function. The displacement is at most $8\cdot2^{-53}$. Clamp the scaled argument to the endpoint range.
* At the same rounded coordinate in $[-1,1]$, recurrence errors in the first-kind terms obey $e_{j+1}\le2e_j+e_{j-1}+8\cdot2^{-53}$, starting from $e_0=e_1=0$. This inductively keeps every computed term below two in magnitude. The sum of the eight errors is below $6000\cdot 2^{-53}$. Multiplication by coefficients bounded by four, addition to the current state, and interpolation of two values below 40 in magnitude contribute less than $10^5\cdot2^{-53}$ in all. The argument and node errors add at most $14 L\cdot 2^{-53}$, with $L\le817$. This total is below $10^{-10}$. The final clip cannot increase the error. Gradual underflow, if any, is smaller than the absolute allowances. The bound also covers the continuous evaluation with no grid arithmetic.

Compute upper bounds for $L,M,S$ and the radii using directed outward adjustments. The first comparison takes $\eta=u$, which includes exact target arithmetic. Also report the wider envelope $\eta=10^{-5}$ as a sensitivity check on implementation accuracy. Check the original 33-node float32 result, and every explicit probe calculated in binary64, against the appropriate interval. A small observed final error does not prove a uniform per-step bound for an arbitrary implementation. The finite-precision claim is conditional on the specified errors. The continuum claim concerns all integer resolutions in exact arithmetic.

## Test only directions that can matter

For score intervals $[l_i,h_i]$ at a question, let $q$ be the third largest lower endpoint. If $h_i<q$, passage $i$ cannot enter the top three. Keep ties. Every discarded passage has three rivals strictly ahead under all admissible perturbations. Conversely, if $l_i$ strictly exceeds the fourth largest upper endpoint, the passage must be in the first three. If only three candidates remain they are all guaranteed. These statements require no labels.

Partition integer resolutions into $2$, $3$ to $4$, $5$ to $8$, and so on through $4096$. At the start of each range, form the bound for **all** larger resolutions. Retain the candidates above. Compute the sparse interpolation at each integer size in that range just for these candidates. At every update the two neighboring sample values suffice. Record possible membership and guaranteed membership in the top three separately. If no as-yet-unwitnessed passage can possibly enter, stop. The last range from 4,097 onward may be covered by the wider envelope alone. Keep any unresolved passage in the upper bound. Larger explicit probes can supply additional witnesses. Never count the conceptual grid size as evaluations performed.

After freezing these sets, give each question to an oracle. If none of its marked addresses is even possible, no admissible choice of one resolution can succeed. If one is guaranteed for a particular resolution then the oracle can achieve that success. Pooling these two counts bounds what changing the grid can do. It does not bound reweighting, changing model noise, combining rankings, changing evidence units or solving a different equation.
