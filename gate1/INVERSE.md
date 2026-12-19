# An inverse we can prove exists

The original problem asks for an equation whose solution reproduces a text's embedding trajectory. A unique solution to a forward equation does **not** by itself imply that one can find the coefficients for a specified solution. This family gives a constructive result about the inverse. The design is exploratory and separate from the [first fixed tests](REPORT.md).

## A nonlinear family with bounded sensitivity

Use a finite position grid with $N$ rows, $d=24$ channels, $N$ a multiple of $m=9$, and the Frobenius norm. Each row is a projected contextual embedding. Group positions by their offset within a block of $m$. Let $B$ be an $N$ by $r$ matrix with orthonormal columns selected by the writer, let $\Theta$ be $r$ by $d$ and let $c=B\Theta$. The $r$ spatial modes, scales and finite-precision coefficients count against the budget. The solution $u$ starts at zero.

$$
\dot u=-\lambda u+c+G(u),\qquad \lambda=0.5,\qquad
G(u)=0.12(P-P^\top)u+0.12(z\odot Pz)+0.21 A(z),\qquad z=\tanh u.
$$

Here $P$ rotates the channels of every row. Let $\mu_j$ be the mean of the rows of $z$ with offset $j$. For each row form a query from its current value. Recompute the means, keys, values and attention probabilities at every evaluation.

$$
\ell_{ij}=\alpha\langle z_i,P\mu_j\rangle/d,\quad
p_{ij}=\operatorname{softmax}_j(\ell_{ij}),\quad
A_i(z)=\sum_{j=1}^m p_{ij}P^\top\mu_j,\qquad \alpha=1/2.
$$

Every input position participates through a mean. This deliberately inexpensive pooling assumption loses individual keys. The [full interacting-particle experiment](NONLOCAL.md) tests the other choice. This system also has direct nonlinear interactions between channels. At an increasingly large constant state, the derivatives through tanh tend to zero. The surviving skew term rules out a globally conservative Euclidean field. At the origin every source row contributes to every output row through the value term. No word, sentence, position-specific key or value is supplied to the reader.

## Derivative bound

For a perturbation $D$ of $z$, denote the corresponding perturbation to $\mu_j$ by $\bar D_j$. For finite $z$ inside the unit cube, $|\ell_{ij}|\le\alpha$ and $p_{ij}\le e^{2\alpha}/m$. The change due to the values alone at a query has norm bounded by $b_i=(\sum_j p_{ij}\|\bar D_j\|^2)^{1/2}$. Jensen's inequality gives $\sum_i b_i^2\le e^{2\alpha}\|D\|_F^2$ because the groups have equal size. The logit perturbation satisfies

$$|d\ell_{ij}|\le \frac{\alpha}{\sqrt d}(\|D_i\|+\|\bar D_j\|).$$

The probability term in $dA_i$ is $\sum_j p_{ij}(P^\top\mu_j-A_i)d\ell_{ij}$. By Cauchy–Schwarz its norm is at most $\sqrt d$ times the root mean square logit perturbation, and hence at most $\alpha(\|D_i\|+b_i)$. Combining terms over all rows gives $L_A\le\alpha+(1+\alpha)e^\alpha$. Tanh is 1-Lipschitz. The componentwise product in $G$ is at most 2-Lipschitz by splitting its difference into two products. Thus

$$L_G\le L=0.24+0.24+0.21[\alpha+(1+\alpha)e^\alpha]<1.105.$$

All matrix norms in the argument are independent of text length. The complete field is globally Lipschitz for each finite record, so there is a unique global solution. The direct cross-position effects are bounded. That does not imply they are useful.

## Inverting the endpoint, even in a subspace

Let $F(c)=u(1)$ and write $F(c)=ac+R(c)$, $a=(1-e^{-\lambda})/\lambda$. From the variation-of-constants formula, Grönwall's inequality gives

$$\|u_c(t)-u_{c'}(t)\|_F\le b(t)\|c-c'\|_F,\qquad b(t)=\frac{e^{(L-\lambda)t}-1}{L-\lambda}.$$

The nonlinear remainder is the integral of $e^{-\lambda(1-t)}G(u_c(t))$. Subtracting these integrals and integrating $L b(t)$ against that kernel gives $L_R\le b(1)-a$. With $a\approx0.787$ and $b(1)<1.376$, the bound $q=(b(1)-a)/a$ is below 0.75. In particular $2a-b(1)>0$.

For **any** input $Y$ and fixed orthonormal $B$, the following equation for the coefficients has a unique solution.

$$B^\top F(B\Theta)=B^\top Y.$$

Indeed the iteration
$$
\Theta_{k+1}=\Theta_k+\frac{B^\top [Y-F(B\Theta_k)]}{a}
$$
is the map $\Theta\mapsto[B^\top Y-B^\top R(B\Theta)]/a$, a contraction by $q$. The Banach fixed-point theorem gives existence, uniqueness and convergence. At every iterate the distance from the solution is at most $\|B^\top(Y-F(B\Theta_k))\|_F/(2a-b(1))$. All these claims concern the mathematical endpoint and real coefficients. Numerical error in that endpoint evaluation must be included in any certificate computed from it.

For full rank, this constructs an exact continuous inverse. With fewer modes it recovers precisely the selected projection. The residual orthogonal to that subspace may still be large. In fact, for the exact coefficient $\Theta_*$ and serialized coefficient $\bar\Theta$,

$$
\|Y-F(B\bar\Theta)\|_F
\le \|(I-BB^\top)[Y-R(B\Theta_*)]\|_F
       +b(1)\|\bar\Theta-\Theta_*\|_F.
$$

The first term includes nonlinear structure the dynamics can generate outside the retained modes. It can help or hurt. For a linear reader with logit rows $w_j$, any position with a winning margin against rival $j$ greater than $\|w_{\rm win}-w_j\|_2$ times that row's state error keeps the same comparison. This can certify **teacher agreement** on a row. Correctness still depends on the teacher.

## Why this matters and what remains open

This identifies three possible failure points separately. The chosen subspace can miss important distinctions. The nonlinear remainder can create unintended changes. Finite precision can overturn a small decision margin. A finer numerical solve alone cannot restore omitted modes. Always compare with the static projection using exactly the same modes, quantized coefficients and charged metadata, and with a separately fitted nonlinear static control. An inverse theorem is not a compression theorem.
