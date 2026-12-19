# What can the evolution contribute?

The target in these experiments is an ordered array of contextual embeddings. The solution may move information between rows of that array. Irreversible losses at the input, compression, and task readout are separate issues. All bounds below concern one of these interfaces.

## 1. Identical drives and lost rows

For the pooled [checkpoint law](https://github.com/arjmandi/vectorai/blob/5635d3a/gate1/spectral.py) write

$$
\dot u_i=c_i-\tfrac12u_i+f(u_i,M(u)),\qquad u_i(0)=0.
$$

Here $M$ contains nine offset means of $\tanh u$. The row operator combines a skew channel shift, a product of neighboring channels and attention over those shared means. It is smooth, and its growth is bounded by an affine function of the state norm because the products and attention values are bounded. This gives existence and uniqueness on the finite interval. The antisymmetric channel shift alone produces a nonsymmetric diagonal block of the Jacobian at the origin. A remote row can change the mean and hence another row's derivative.

Along any solution $M(u(t))$ is a common input. Rows with equal $c_i$ therefore solve identical initial value problems. A common position-independent readout must produce a single prediction per equality group. For label counts $n_{G,y}$ and target rows $H_i$,

$$
E_{\mathrm{labels}}\ \ge\ \sum_G\left(|G|-\max_y n_{G,y}\right),\qquad
\mathrm{SSE}\ \ge\ \sum_G\sum_{i\in G}\|H_i-\bar H_G\|^2.
$$

The first follows by counting correct labels and the second by completing the square around the mean. [The implementation](first.py) groups numerical values exactly, both before rounding and after reading the paid coefficients back. This argument does not extend to nearly equal rows, arbitrary side information, or question decoders supplied with a position. The after-rounding result applies to the actual record. A pre-rounding collision need not survive serialization.

On the [shuffled panel](checks.csv), the old positional basis forced 32,502 fact errors in 873 conflicting groups before rounding and 32,503 in 874 afterwards. It made 43,065. The paid factor basis reduced both fact bounds to zero. On shuffled edits its bound was still zero but 85 facts were wrong. On independent scenes its constant layout forced 57,416 of 57,936 errors. These numerical bounds refer to 60,480 rows per version.

For the orthogonal projection $P$ onto selected modes, put $e=H-PH$, $w=(I-P)\hat H$ and $h=P\hat H-PH$. Orthogonality gives

$$
\|H-PH\|^2-\|H-\hat H\|^2=2\langle e,w\rangle-\|w\|^2-\|h\|^2 .
$$

Escaping the span helps only when the new component aligns sufficiently with the missing one. In particular a positive derivative at zero interaction only tests infinitesimal motion. [Checks](checks.csv) and [the decomposition](precision-check.csv) separate the selected ideal projection, the unrounded inverse and the deployed record. The projector is diagnostic and has no finite-rate entitlement.

## 2. A nonlocal nonlinear law with an exact direct competitor

[Ownership code](owner_code.py) transmits event order, object and pickup actor, then a cyclic shift among the four transfer participants. For a transfer the shift maps its donor to its recipient. The unknown donor or drop actor is inferred from the previous relevant event. Paid breakpoints supply a fresh actor. No oracle links are sent to the reader. It builds predecessor lists by object from the record.

Let $D$ be maximum hidden predecessor depth. Give each known anchor its one-hot actor vector in seven dimensions. Start unknown actors at the uniform vector. For an unknown row $i$, take up to six earlier events of that object, most recent first, and write $j_r$ for the event at lag $r=0,1,\dots$. The value $V_j x_j$ is a permutation of the actor coordinates for a transfer, the identity for a pickup, and zero for a drop. With a one-coordinate cyclic shift $R$,

$$
\begin{aligned}
g&=\log(32(D+1))+1,\qquad T=4(D+1),\\
a_{ir}(x)&=\operatorname{softmax}_r\big(-gr+\tfrac12\langle R x_i,x_{j_r}\rangle\big),\\
\dot x_i&=\sum_r a_{ir}(x)V_{j_r}x_{j_r}-x_i .
\end{aligned}
$$

The mask is causal. Values and attention weights use the evolving states. A later unknown can depend on an earlier unknown while the reverse derivative vanishes. For a chain with such a dependency the field is nonconservative. A stream with no unresolved predecessor is a degenerate case. The nonnegative unit $\ell_1$ ball is invariant by convexity and the inward drift on its boundary. Smoothness there yields a unique solution.

**Claim.** On a well-formed encoded stream, taking the most likely actor at time $T$ returns exactly the actor produced by the discrete prefix scan. The latest predecessor of any unanchored event must exist and cannot be a drop. Actors and permutations must stay in the supported universe. Truth of the original text's chain requires that every violation has been encoded.

**Proof.** Each content term in a logit is between 0 and $1/2$. Attention mass beyond the latest predecessor is at most

$$
\epsilon=\frac{\exp(1/2)}{\exp(g)-1}.
$$

For the scan's target coordinate $c_i$, let $\delta_i=1-x_{i,c_i}$. It vanishes on anchors. The latest predecessor contributes at least $(1-\epsilon)(1-\delta_{j_0})$ to the correct coordinate. All other contributions are nonnegative. Hence
$\dot\delta_i\le \delta_{j_0}+\epsilon-\delta_i$. Integrating with the factor $\exp(t)$ and inducting on depth $d$ gives

$$
\delta_i(T)\le d\epsilon+e^{-T}\sum_{k=0}^{d-1}\frac{T^k}{k!}
\le D\epsilon+2^{d-1}e^{-T/2}<\tfrac12 .
$$

For $D\ge1$ the first term is at most $\exp(-1/2)/32$ and the second at most $e^{-4}$. Depth zero needs no inference. Therefore the correct coordinate is the unique maximum. The proof concerns the continuous endpoint. The deployed RK4 result was separately checked against a high-accuracy integration. The theorem concerns the actor and downstream deterministic embedding lookup, not equality of continuous intermediate states. The [direct prefix product](owner_code.py) has the same document bytes. Strict dominance over it is impossible for this rule under the stated assumptions.

**When a transfer breaks.** On [32 new paired sources](chain-audit.json), every unrepaired ordinary/broken record pair was byte-identical within a method. For 6,228 matched requests the identical packet, question and prefix demanded different answers. Any deterministic reader must miss at least 6,228 of the 24,576 individual requests across the two conditions, for a ceiling of 74.6582%. A randomized reader has the same bound in expectation. This applies even to a decoder with the prefix index. The stronger pair metric requires both versions correct. Storing a two-byte position and one-byte actor at each exception lifted its broken-chain result from 3,030 to 6,144 of 6,144. The mean repair was 145.97 bytes, with paired 95% limits [140.91, 150.94], paid out of unused space. The direct scan achieved exactly the same gain.

## 3. Finite-rate limits for independent scenes

These are source-model bounds. Assume all independent choices of the [nine-statement grammar](https://github.com/arjmandi/vectorai/blob/5635d3a/gate1/pairs.py) are available, with uniform independent draws for the average-case statements. A short list of pseudorandom seeds does not have this entropy. The bounds apply to a fixed-size packet and fixed shared assets independent of the source. They cannot be applied to all books, a tiny finite seed list, or arbitrary evidence queries.

Canonicalize the two moving actors in the order of their first movements. The separate give, denial and affirmation rows have $9\cdot8\cdot7$ ordered positions. The remaining six rows consist of two movements, two acquisitions and two later movements in that order. Permuting four actors, choosing distinct transfer participants, permuting three objects and six locations, and choosing both later two-way orders gives

$$
S=504\cdot24\cdot12\cdot6\cdot720\cdot2\cdot2=2{,}508{,}226{,}560 .
$$

The ordered typed facts determine these coordinates. Conditional on them, seven residual verb choices have sizes $(3,5,5,4,4,5,5)$, giving $W=30{,}000$ distinct wordings. Thus one independent scene costs $\log_2 S=31.2240$ bits in facts and $\log_2 W=14.8727$ bits in wording for a total of 46.0967 bits. A lossless fixed-length record for every $n$-scene text needs at least $\lceil n\log_2(SW)\rceil$ bits by injectivity. At 420 scenes that is 19,361 bits, above 16,384. At most 355 scenes can be guaranteed even with no overhead. If all 32 framing bytes carry no source information the maximum is 349. For the actual split code, fitting its two integer streams in 2,016 bytes likewise stops at 349. [Empirically](lengths.csv), 16 of 16 documents were exact at 349 and zero at 350. This is a wording limit. The facts fit through 420.

**Average-case bound.** First assume every semantic coordinate is recovered for all inputs. For any one packet, the facts are fixed. If a reader has invalid wording at a row, projecting it to any permitted alternative cannot increase its error. The number of texts with at most $r$ erroneous clauses around any possible reconstruction is at most

$$
V_r=\sum_{j=0}^r [z^j]\big[(1+2z)(1+4z)^4(1+3z)^2\big]^n.
$$

With $B$ available bits and $E$ wrong clauses, a union bound over all reconstructions and the tail-sum formula yield

$$
\Pr(E\le r)\le\min(1,2^B V_r/(SW)^n),\qquad
\mathbb E E\ge\sum_{r\ge0}\max(0,1-2^B V_r/(SW)^n).
$$

For the split code, condition on any fixed facts. There are $W^n$ possible texts and $2^{3008}$ possible residual streams. Substituting these into the same calculation gives the third row below. Without any exact-fact requirement, an upper bound on the clause alphabet is $108+168+48=324$ (transfers, movements with placements, and acquisitions). Replacing the product by $(1+323z)^{9n}$ gives a weaker unconditional bound.

| Source assumptions, 420 scenes | Expected errors at least | Expected exact clauses at most |
|---|---:|---:|
| Exact facts, all 16,384 bits available | 540.845 | 85.692% |
| Exact facts, 16,128 payload bits | 607.909 | 83.918% |
| Fixed facts stream, 3,008 bits of residuals | 609.744 | 83.869% |
| No fact guarantee, 16,384 bits | 215.000 rounded | 94.312% |

[Exact integer volumes and entropy estimates](limits.json) are computed by [rate_limit.py](rate_limit.py). These are bounds on an expectation. A finite sample is allowed to exceed one. The looser conditional entropy calculation assigns a per-symbol error probability $p_k=(k-1)/(a+k-1)$ by equalizing derivatives of $h_2(p)+p\log_2(k-1)$, where $h_2$ is binary entropy. The resulting rates inform a fixed trellis schedule. [The decoder](style_code.py) receives the chosen path in the residual budget. Its literal and state objectives select different paths.

## 4. What an unrestricted direct rival would mean

For fixed public assets, a deterministic numerical decoder maps finite packets to states. If a direct competitor may use any program with no limit on operations or shared architecture, it can realize the same fixed-step map by composing the stage operations with shared weights, with no change in document bytes. Calling that unrolling a separate win for either side would confound the question. This observation gives no cheap shortcut, no general equality with a smaller specified network, and no theorem about the ideal exact flow. It explains why tests here report actual direct competitors, their shared costs, independent fitting and the separate ownership proof.

There is also a narrower restriction on a static attention control. A normalized attention output for a head with $t$ fixed value vectors lies in an affine space of dimension at most $t-1$. Center the teacher outputs over queries. Even unrestricted coordinates in the best such affine space incur at least the sum of trailing covariance eigenvalues beyond rank $t-1$ (using the unnormalized scatter matrix). [Measured lower bounds](matching-bounds.csv) use that geometry after grading. At 38 slots and 32 channels this rank argument is vacuous. It offers no bound on a general coupled field.

## 5. A lost denial that no increase in linear precision can restore

At offset eight of [source 40, shuffled with edits](held/40-mixed-420.json) the only correct verbs are place and deny. Consider the linear factor packet after decoding its actual memberships and mode indices. Restrict its mode matrix to this offset and columns $(0,1,2,3,5,6,7,47,48,49)$, replacing the constant by ones. Write its rows as $a_i$. For **any** real channel coefficients and additive head bias, the deny logit minus the place logit must be $a_i^\top b$ for some $b$. Even granting arbitrary $b$ cannot make all the verbs correct.

Let $s_i=1$ for deny and $-1$ for place. Place has index zero so ties go to place. Correctness requires $s_i a_i^\top b\ge 0$ in every row, strictly on denial rows. [The certificate](certificate.json) supplies 420 strictly positive rational weights such that

$$
\sum_i w_i s_i a_i=0.
$$

Taking the inner product with $b$ would make zero strictly positive, a contradiction. [Verification](certificate.py) treats the decoded binary floating-point **basis entries** as exact rational numbers. The search uses a floating-point LP and a small exact linear solve. The equality and positivity checks use exact arithmetic. Only this fixed linear span and an affine head are covered. The proof does not cover a nonlinear reader, rounding artifacts during evaluation, or a change of columns. A collapsed row is unnecessary for this obstruction.

[Replacing mode 144 with 98](exchange-pilot.json) released the restriction at the same rate. The revised linear packet yielded all 2,520 verified answers on this development document. On [fresh sources](exchange-comparisons.csv) the edit-directed writer restored the changed pairs with all three factor readers. A small coefficient error can be harmless, while dropping a discriminating direction cannot be repaired by storing more decimal places in the remaining coefficients.

## 6. A constructive test of off-basis recovery

The [projected field](completion.md) starts at the decoded linear state $Z$ in the span of the paid modes. Each row has a fixed shortlist of training prototypes, and a shared popularity estimate based on **current** row-to-prototype scores. For $Q=I-P$ it evolves by $\dot u=Q(B(u)-u)$. The list selection is a deterministic function of the wire. With those lists fixed, the smoothing constant keeps the log counts finite. A finite bank of prototypes bounds $B$, and softmax and all other operations are smooth. This gives a unique global trajectory on the required finite interval. Since $P Q=0$, $Pu(t)=Z$ at all times, including in exact-arithmetic Runge–Kutta stages.

The following two diagnostics answer different questions.

* The initial gain slope is $2\langle H-Z,Q(B(Z)-Z)\rangle$. It can be positive even when $\|Z-PH\|^2\ge\|H-PH\|^2$. In that case the invariant span alone rules out beating the unrounded projection. For identical shortlists and initial rows in one offset, the unprojected relaxed law has a separate equality obstruction from shared counts. Under projected dynamics the correction also depends on the two rows of $P$, so equality of $Z$ alone does not generally suffice.
* For any $a$ in the span and $b$ orthogonal to it, $a^\top Jb=0$ for the projected derivative $J$. A nonzero $b^\top Ja$ therefore witnesses asymmetry. On the regular pilot at temperature 0.008 the two directional estimates were below $10^{-11}$ in absolute value and 0.456 respectively. A perturbation at one row had derivative norm 1.56 on **other** rows even with the projection removed. This is numerical evidence of interaction, independent of reconstruction quality. [Revised audit](completion-check.json) computes the two directions separately for each law. The [first audit](completion-check-initial.json) repeated the projected derivative in the relaxed rows and is superseded for that quantity. Their endpoint checks are unchanged.

[Per-source geometry](completion-geometry.csv) uses the temperature and horizon selected on the finite packet. The ideal-initialization diagnostic recalculates its shortlist from $PH$. It is a counterfactual, with infinite precision, and never an eligible contender. The relaxed equation releases the projected constraint. The [direct comparators](completion-comparisons.csv) are necessary because the prototype dictionary may already contain the missing structure.

