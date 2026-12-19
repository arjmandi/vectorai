# What the inverse experiment can prove

[Question and equation](GATE.md) · [Storage and comparisons](FIT.md) · [Calculations](bounds.py)

Let $T$ be a collection available only to a writer. With a fixed teacher $Y_T$, public coordinate distribution $\nu$ and a cap $C$ in bytes, the aim is

$$
\inf_{w\in {\cal W}_C}\ \mathbb{E}_{x\sim\nu}
  \|R\,h(1;x,\operatorname{unpack}(w))-Y_T(x)\|^2.
$$

Here $\mathcal W_C$ is the set of valid records of length $C$. The map $R$ selects the first $d$ channels. Each allowed record specifies one equation including its shape and all coefficients. The public initial state is zero and both rings are periodic. The book objective uses sample directions at the writer and new questions at the evaluator. On the controlled texts, $x$ is the full public position grid and error is averaged over its sites. The downstream question does not enter that writer. A finite search space has a minimum if nonempty. The optimizer supplies a **feasible point**, with no global optimality certificate. The unique solution result below concerns the forward map. Several different parameters may approximate the same text.

## A unique solution with directed coupling

Stack $J$ sites and $m$ channels. Let $S$ shift the sites down by one, $P$ shift channels down by one within sites, $A,B$ be the block-diagonal lifted matrices and $I$ the identity. Define

$$
G=I+S/4-S^\top/8,\qquad
L=-0.7I+0.17(P-P^\top)+0.09(S-S^\top).
$$

The field is $f(h)=Lh+A\tanh(Gh)+Bx+b$. The two shifts are orthogonal. Since tanh is 1-Lipschitz coordinatewise, a global Lipschitz bound in the Euclidean norm is

$$\operatorname{Lip}(f) \le 0.7+0.34+0.18+1.375\,\|A\|_2.$$

The Picard integral map contracts on every sufficiently short subinterval, with the same bound independent of the starting value. Iterating such intervals gives existence and uniqueness on $[0,1]$ for every finite record and input. This also applies to the actual rounded matrices.

For $J,m\ge 3$ the field cannot be the Euclidean gradient of a scalar energy, even with a minus sign. Its Jacobian is $L+A\,\mathrm{diag}(\mathrm{sech}^2(Gh))G$. At $h=r\mathbf1$, $Gh=(9r/8)\mathbf1$. As $r\to\infty$ the Jacobian tends to $L$, with opposite nonzero off-diagonal entries $+0.09,-0.09$ across sites and $+0.17,-0.17$ across channels. A field that was everywhere a gradient would have a symmetric Jacobian, and so would its limit. The same calculation establishes genuine neighbor dependence independent of any learned term. Also $G$ is invertible since $\|G-I\|_2\le3/8$. If $A\ne0$, along $h=G^{-1}te_j$ for a nonzero column $Ae_j$ the nonlinear term is $Ae_j\tanh t$. It cannot be an affine field.

These are structural guarantees. To assess utility, use the fitted interventions and refitted static comparisons. A required coupling can still be irrelevant or harmful. On the novel panel coupling is **among heads** and the coefficients summarize the book's entire key/value population. On the statement panel coupling is **among text positions**. Neither panel alone tests a jointly coupled model of novel positions, heads and arbitrary natural-language answers.

## Stability of a compressed record

Let $a=\|A\|_2$, $\lambda=-0.7+1.375a$ and $D=Jm$. Compare two systems of the same dimensions starting at zero. Write $e=h-\tilde h$. The two skew terms contribute exactly zero to $e^\top L e$ beyond the damping. Splitting the difference of the nonlinear terms and using $\|\tanh(\cdot)\|\le\sqrt D$ gives

$$
\frac{d}{ds}\|e\|_2 \le \lambda\|e\|_2+
   \sqrt D\,\|A-\tilde A\|_2+\|B-\tilde B\|_2\|x\|_2+\|b-\tilde b\|_2.
$$

Interpret the derivative at zero as an upper right derivative. Integration multiplies the constant term by $(e^\lambda-1)/\lambda$ or 1 at zero. A bounded record error therefore yields a bounded forward error. The bound can be loose. In particular it says nothing about semantic margins. If the true class $j$ for an attribute wins by margins $\ell_j-\ell_k>0$, a sufficient condition for that fact to survive an endpoint error $\epsilon$ is $\ell_j-\ell_k>\epsilon\|w_j-w_k\|_2$ for all competitors $k$, by Cauchy-Schwarz. A small global mean error need not protect a rare negation.

## Why a large ring can remain local

A long sequence gives this equation many coupled sites. It does not give it long-range transport in a unit interval. The following bound isolates that issue.

Fix the record. Change its time-independent drive $Bx+b$ by a vector of norm 1 supported on a set of sites $U$. Compare endpoints on sites $V$ whose shortest distance around the ring from $U$ is at least $r$. The mean-value formula writes the difference equation as a forced linear time-varying system. Its block-diagonal part has logarithmic norm at most $\alpha=a-0.7$, because channel transport is skew and each diagonal tanh slope is in $[0,1]$. The off-diagonal part acts only on neighbors and has norm at most $\beta=0.18+0.375a$.

The propagator of the diagonal part from $s$ to $t$ has norm at most $e^{\alpha(t-s)}$, by differentiating squared norm. Expand the variation-of-constants formula in insertions of the off-diagonal part. Terms with $k<r$ insertions vanish on $V$. Each remaining term has norm at most $e^{\max(0,\alpha)}\beta^k/(k+1)!$. The factorial is the volume of the time-ordered simplex, including the forcing time. The series converges absolutely. Whenever $r+2>\beta$ this gives

$$
\|e_V(1)\|_2 \le e^{\max(0,\alpha)}
 \frac{\beta^r}{(r+1)!}\,\frac{1}{1-\beta/(r+2)}.
$$

For $a\le5$ and $r=16$ the upper bound is $2.37\times10^{-8}$ for a unit forcing perturbation. See [the table](results/locality.csv) and check each record's **rounded** spectral norm before applying it. This concerns transport at fixed coefficients. Refitting on a new text can change all coefficients and sites together. The public Fourier code can also convey global position. This bound cannot exclude useful global structure in learned parameters. It does suggest testing nonlocal coupling when the meaning depends on distant events.

## An example where exact recovery at 2% is impossible

Take all 48 English clauses formed by four names, six rooms and two polarities, using one form per choice. Build a text by permuting 42 copies of each. All texts have 2,016 statements and exactly 54,096 UTF-8 bytes with the chosen newlines. A 2% record has at most 1,082 bytes or 8,656 bits. There are

$$M=2016!/(42!)^{48},\qquad \log_2 M=11{,}072.91$$

distinct sequences. No encoding into $2^{8656}$ possible records can recover all of them exactly with a fixed shared decoder. Side information that depends on the chosen permutation would have to be charged.

For a uniform random member, let $p_i$ be the probability of an incorrect reconstructed symbol at position $i$, and $p$ their average. Since the record supplies at most 8,656 bits, the conditional sequence entropy is at least $\log_2 M-8656$. Subadditivity bounds it above by the sum of conditional symbol entropies. An error indicator and a choice of one of 47 other symbols suffice to specify a symbol given the prediction. Applying concavity to their costs gives

$$ h_2(p)+p\log_2 47\ \ge\ (\log_2 M-8656)/2016. $$

The smallest possible $p$ is at least 12.035%. [Reproduce the calculation](results/counting.json). This example concerns **full fact recovery** for a specified source distribution. It does not lower-bound errors on the actual benchmark's selected questions. A query can reveal most of the fact, and the writer might preserve relevant distinctions while losing others. More accurate integration can recover information already in the record but cannot distinguish two texts with identical records and questions.

## Which hypotheses remain empirically meaningful?

* **Coupling is an experimental constraint.** A tied predictor can also compress repeated patterns by sharing coefficients across positions without coupling its states. Conversely, an enormous coupled system can store every token if allowed per-position parameters. The byte limit and the information available to the decoder are essential to which claim is tested.
* **Asymmetry requires care.** The Jacobian of a gradient field with respect to the evolving state must be symmetric in Euclidean coordinates. A map from an external query to an output need not be symmetric even at the minimum of a quadratic energy. For example $E(z;q)=\|z-Cq\|^2/2$ has minimizer $Cq$ for arbitrary nonsymmetric $C$. We deliberately use a nonconservative state field and prove that property directly.
* **A representation advantage is relative to the competitor class.** For any fixed finite explicit rule, unroll its arithmetic graph into a feed-forward computation, referencing the same stored matrices wherever they recur. It has exactly the same bytes and outputs as that numerical implementation. No strict advantage over *every* static graph with shared weights is possible under that definition. A gain over SVD, quantized KV, clustering or independently fitted direct networks is a precise and meaningful narrower claim.
* **Uniqueness, coupling and nonlinearity do not settle solution cost.** No proof about absence of shortcuts, no solver comparison and no field generator follow from this analysis. The goal here is to decide if the stored equations deserve those later tests.
