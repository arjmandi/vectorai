# An all-depth result for seven natural date swaps

**Every one of 7,288 first choices is fixed for the entire forward trajectory.** This is a result for the 14 development packets at 896 bytes in the [date-swap screen](counter-screen.md). The frozen public vectors, attention weights and likelihoods decoded from these packets define the real differential equations below. The proof uses integer enclosures. No sampling of trajectories enters the decision.

[Proposed bounds](int-witness.json) · [Verification](int-proof.json) · [Checker](int_check.py) · [Independent arithmetic tests](test_int_tube.py) · [Preliminary floating-point study](reach.md)

## Consequence for the hypothesis

Use the [attention and recurrence law](relation-law.md#equation) with the hard lift. It recomputes four heads over the other positions, with positive leave-one-out counts. Its probability trajectories need not be stationary. In this example a direct policy can return the highest local mass at depth zero and apply the same three contextual blocks. At exactly the same per-document price, **the resulting contextual states and every deterministic answer are identical** to those of the continuous equation at any finite depth. The reader needs neither an invariant-region calculation nor an extra bit to use this policy.

The two policies both chose all 7,288 source pieces correctly in the earlier [first-choice test](counter-modes.md). The proof does not use correctness. It excludes any advantage or damage from changing the continuous endpoint time on these packets. The assumption that the lift discards the probability magnitudes matters. This result cannot be applied to posterior averaging, a different observation allocation, a different equation, or the separately fitted [reserved comparison](counter-registered.md). It gives no guarantee that a finite implementation of an integrator will stay inside a certified region.

## Sufficient condition

Let $a_i$ be a candidate winner at position $i$. Use the following two kinds of closed convex region $D$ in the product of probability simplices.

* A row bound requires $1-q_{ia_i}\le r_i$ where $r_i<1/2$.
* Individual bounds require $q_{ib}\le r_{ib}$ on each $b\ne a_i$ where $r_i=\sum_{b\ne a_i}r_{ib}<1/2$.

Let $F$ be the forcing probability vector in $\dot q=F(q)-q$. The checker proves $q(0)\in D$ and $F(D)\subseteq D$. This is sufficient even with non-strict inequalities. For example, on any sufficiently short time interval the Picard iteration of

$$
q(t)=e^{-t}q(0)+\int_0^t e^{s-t}F(q(s))\,ds
$$

is a contraction on continuous paths in $D$ with fixed initial state. Indeed $F$ is Lipschitz on the compact simplex, and the contraction factor is at most $L(1-e^{-t_{\max}})$. The right side maps these paths into the same set by convexity and closedness. Repeat with the same interval length. Uniqueness identifies this path with the original solution on every finite interval. All competitors have mass at most $r_i$, hence the winning gap is at least $1-2r_i>0$ at every depth.

## Why the first bound failed

For any query, key or value feature $v$ and a row bound, the difference from $v_{ia_i}$ lies in $r_i$ times the convex hull of all $v_{ib}-v_{ia_i}$, including zero. The [first search](int-pilot.json) used coordinate intervals for that hull. It certified ten entire records. In collection 1 at position 299 the upper bound on the total competitor mass grew beyond one half when fed back into the estimates. In collection 3 at position 491 the attempted regions still failed after eight passes.

Separate bounds preserve the fact that almost all of the uncertain mass can be concentrated on one competitor. They replace the hull by a sum of intervals $[0,r_{ib}](v_{ib}-v_{ia_i})$. For unnormalized masses $m$ the old test upper bounds $1-F_{ia_i}$ by $M/(\underline m_{ia_i}+M)$ with $M=\sum_{b\ne a_i}\overline m_{ib}$. The new one bounds each $F_{ib}$ by $\overline m_{ib}/(\underline m_{ia_i}+\overline m_{ib})$. Both follow from monotonicity of the ratios. The [second search](int-refine.json) covered both orders of collection 1 in five passes and both orders of collection 3 in three. A proposed region only counts after one separate full check. There is no assumption that the search converges.


## What is checked exactly?

* **Fixed coefficients.** Treat the packet's decoded log likelihoods and group assignments, the projected public directions, the shared prior log counts and the learned real-valued weights as their exact stored binary values. The [verifier](int_check.py) fingerprints those arrays per packet. Initial probabilities, centers, smoothed counts and attention weights in the mathematical equation are recomputed by enclosures. Invalid slots are omitted. The positional log distance interval includes both the stored single precision distance and the exact logarithm, checked by exponentiation. The calculation does not certify training, likelihood generation from ideal real observations, the floating-point solver or the final QA model's correctness.
* **Linear operations.** The [interval library](int_interval.py) uses a grid of $S=2^{23}$ units per one. Multiplying a finite binary input by this power of two and rounding outwards gives integer endpoints. For interval matrices $A,B$ with integer centers $a,b$ and radii $u,v$, bound $|AB-ab|\le u\max |B|+|a|v$ entrywise using nonnegative matrix products. This follows by adding and subtracting $aB$. Integer division rounds outwards. For the nonlinear branch, apply the monotone tanh to interval endpoints. Contrast the candidate vectors with the winner **before** applying the uncertain outputs. The factor $7/(10\sqrt{96})$ uses integer square root of the squared quantity on the working grid, with an extra unit at each side.
* **Exponentials.** With $x=1/S$, the cubic and quadratic alternating Taylor polynomials enclose $e^{-x}$. Round outward on a $2^{90}$ grid and form integer powers by repeated multiplication. Split a nonnegative argument $z/S$ into blocks of 4,096 steps and its remainder. Store the two sets of power bounds in units of $2^{-28}$, multiply and round outwards. Beyond 32 use zero and the upper bound at 32. For final probability comparisons square bounds on the half exponential to retain small masses. Use Python integers for the large odds products and checked signed 64-bit arithmetic for matrices.
* **Attention.** Subtract one common logit upper bound per receiver, bound the exponentials, zero self weights and bound the numerator using sign-aware interval products of the weights with value endpoints. Divide by the positive interval for the weight sum. The [tube implementation](int_tube.py) adds the leave-one-out counts using bounds for every other position and verifies that the count floor cannot bind. The same candidate mass ratios bound both the initial state and forcing. A candidate winner chosen by ordinary floating point is only a proposal. If it is incorrect, the initial majority check cannot pass.

## Numerical receipt and replay

The smallest certified gap across the 14 checks was **8,148,790 / 8,388,608**, greater than 0.9714. There were 106,378 positive constraints. For 100,799 the upper bound on the forcing met the proposed integer endpoint exactly, mostly very small competitor masses. A strict inward inequality would reject a valid inclusion. The smallest certified probability gap is a bound on separation, not a population confidence limit.

Each policy paid 448 header bytes, 5,612 region bytes and 51,872 signs, with no padding, for 12,544 bytes total. The [proposals](int-witness.json) contain compressed little-endian arrays of unsigned 32-bit upper bounds in units of $1/S$. They are proof material only. No proposal or per-position extra information is passed to the reader. Checking all 14 took 20.34 seconds with peak process RSS 1,473,970,176 bytes on the study machine. This analysis gives no measured serving advantage.

A [fresh restore](int-restored.json) regenerated all 28 development payloads at the two rates. All 14 checked 896-byte packets, decoded coefficient fingerprints and individual proof outcomes matched on rerun. Use `bash gate1-research/replay.sh proof` to create a fresh output directory and repeat this check.

Use the same [public restore kit](counter_restore.py) and verified source as the date comparison. From the baseline gate1 directory with OUT pointing to this evidence directory and its Python path configured, create a fresh restore directory. Copy counter-screen.json and int-witness.json into the restore directory. Run counter_packets.py there to regenerate both rates from the source with the original writer, checking the recorded SHA-256 digests. Then int_check.py needs only public assets, the proposed caps and the 14 corresponding payloads. Compare the coefficient hashes, minimum gap, record count and per-record results with [the receipt](int-proof.json). Running int_pilot.py, int_refine.py and int_propose.py in order regenerates the proposed caps if desired. The tests include decimal comparisons with the exponential and tanh bounds, exact rational product checks, signed attention corners, rejected false proposals and comparisons against sampled full targets.
