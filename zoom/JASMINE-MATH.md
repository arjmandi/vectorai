# An optimal way to sample a field of attention responses

[Question and tests](JASMINE.md) · [Definition of the intervention](ORCHID.md)

The result concerns the preference response after fixing the derivatives at the unmodified model. We can bound the error from storing fewer numbers. The difference from a new model run is a second error, outside that bound.

## How a word becomes a curve

In one head let $A_j$ be the original attention weights, $V_j$ the values, $Y=\sum A_j V_j$, and $w$ the derivative of a scalar objective with respect to the output $Y$. The log-gate derivative at key $j$ is
$g_j=A_j\langle w,V_j-Y\rangle$.
For a set $G$ of key positions, let $p=\sum_{j\in G}A_j$ and $c=\sum_{j\in G}g_j$. The new weight on $G$ after multiplying its unnormalized weights by $v$ is $v p/(1-p+v p)$. Its derivative with respect to $-\log v$ is minus the mass times its complement. Direct substitution gives

$$
\langle w,Y-Y_v\rangle = \frac{(1-v)c}{1-p+vp}.
$$

That formula is exact in one head. When summing over layers, use the unmodified input and the original adjoint at every head. The sum has the correct derivative at $v=1$ by the chain rule, since each log gate is an independent input to the whole computation. The finite change in the network need not equal this sum.

Set $x=1-p$, $t=v/(1-v)$, $b=c/x$ and $f_t(x)=x/(x+t)$. Then $b f_t(x)$ is the contribution. Here $b=p\langle w,\bar V_G-\bar V_{G^c}\rangle$ in terms of conditional means for nonempty groups of positive mass. This last expression is safer than dividing a small residual by $x$ when $p$ rounds to one. If $p=0$, take $b=0$. If all mass is in $G$, true removal leaves no distribution. The following theorem assumes positive complement mass.

## The exact risk of a future request

Let $0<a<d$ and let $\nu$ be a signed measure supported on $[a,d]$, with total variation at most $B$. For attention use $d=1$ and $\nu=\sum b_i\delta_{x_i}$. A writer stores $F(0)$ and $F(t_1),\ldots,F(t_r)$ at distinct positive settings, where $F(t)=\int f_t\,d\nu$. The decoder must estimate $F(t)$ for a **later** query. Define

$$
s_t=\sqrt{\frac{t+a}{t+d}},\quad
h_t=\frac{t(d-a)}{2(t+a)(t+d)},\qquad
D(s,u)=\frac{u-s}{u+s}.
$$

**Theorem 1.** At any $t\ge0$, the smallest possible worst-case absolute error over these sources, even with arbitrary nonlinear decoding, is

$$
B E(t)= B h_t\prod_{j=1}^r |D(s_t,s_{t_j})|.
$$

The formula includes $r=0$. Interpret $t=\infty$ by its limit, with known answer zero. One linear decoder simultaneously attains this bound at every $t$. The lower bound needs only $r+2$ atoms. It is a bound for the class of possible inputs, not an assertion that any trained transformer's outputs fill this class.

### A decoder that can be used without solving a linear system

At endpoints or stored queries return the known value. Otherwise write $s_j=s_{t_j}$ and $P=\prod_j D(s_t,s_j)$. Use

$$
w_j=\frac{h_t}{h_{t_j}}\prod_{k\ne j}\frac{D(s_t,s_k)}{D(s_j,s_k)},\qquad
w_0=f_t(a)-\sum_j w_j f_{t_j}(a)+h_t P.
$$

Return $w_0 F(0)+\sum_j w_jF(t_j)$. If each stored value is perturbed by at most $\epsilon$, add $\epsilon\sum_{j=0}^r |w_j|$ to the bound. Rounding the coefficients and performing the final dot product can introduce further error. The limiting formula at a stored node has its matching weight one and all others zero.

### Proof of the upper bound

Put $m=(a+d)/2$, $l=(d-a)/2$ and $x=m-l(z+z^{-1})/2$. For $z=e^{i\theta}$, $0\le\theta\le\pi$, this increases from $a$ to $d$. For a positive setting $u$, the solution inside the unit disk of $x=-u$ is $q_u=(1-s_u)/(1+s_u)$. Include the requested $t$ together with the stored positive settings in the product

$$
H(z)=\prod_{u\in\{t,t_1,\ldots,t_r\}}\frac{z-q_u}{1-q_u z},
\qquad C(x)=\frac{H(z)+H(z)^{-1}}{2}.
$$

The function $C$ is invariant under $z\mapsto1/z$. Indeed it is rational in $x$ with at most the indicated simple poles at $-u$. To see this, multiply by $\prod_u(x+u)$. Each factor in the denominator pairs with its reciprocal. The result is a Laurent polynomial invariant under inversion, with powers from $-(r+1)$ to $r+1$, hence a polynomial of degree at most $r+1$ in $z+1/z$. This is a rational Chebyshev construction related to the [classical prescribed-pole theory](https://doi.org/10.1112/jlms/50.3.501).

On the unit circle $|H|=1$, so $|C|\le1$. Each factor's phase increases from zero to $\pi$ with derivative $(1-q_u^2)/(1-2q_u\cos\theta+q_u^2)>0$. Thus $C$ alternates between $+1$ and $-1$ on $r+2$ ordered points, including the endpoints.

At $x=-u$, the residue of $C$ is
$$
\frac{x'(q_u)}{2 H'(q_u)}
=\frac{(u+a)(u+d)}{l}\left(\prod_{v\ne u} D(s_u,s_v)\right)^{-1},
$$
where the derivative in the numerator is with respect to $z$. This uses $(q_u-q_v)/(1-q_u q_v)=D(s_u,s_v)$. The residue of $f_t$ at $-t$ is $-t$. Therefore $f_t+h_t P C$ has no pole there. Matching its remaining residues gives precisely $w_j$ above. The only possible remainder is constant because the rational functions are bounded at infinity. Evaluation at $a$, where $C=1$, supplies $w_0$. The error function is $-h_t P C$ on $[a,d]$. Integration proves the bound.

### Two impossible-to-distinguish sources

Let $x_0<\cdots<x_{r+1}$ be the alternating points. Put $Q(x)=\prod_j (x+t_j)$. The signed weights

$$
u_i=\frac{Q(x_i)}{\prod_{k\ne i}(x_i-x_k)}
$$

annihilate the stored observations. Indeed each stored function multiplied by $Q$ is a polynomial of degree at most $r$. The sum against these weights reads its zero coefficient of degree $r+1$ by polynomial interpolation. The signs alternate and hence agree with those of the error up to a common sign. Scale the signed measure to total variation $B$ and consider it and its negative. Both give the identical zero record. The desired answers are $\pm B E(t)$. A nonlinear decoder cannot improve the worst of these two errors.

If an endpoint would force an impossible zero mass in a finite-logit head, approximate it from inside and form the weights afresh. The supremum is unchanged by continuity. Any interior atom is realizable by a two-key head with masses $1-x,x$ and scalar value contrast $b/(1-x)$, if value contrasts are unrestricted. Additional restrictions on learned weights may improve the result.

## Where to take the samples

For $\sqrt{a/d}\le s\le1$ let
$$
W(s)=\frac{(d s^2-a)(1-s^2)}{2s^2(d-a)},\qquad
R(s)=W(s)\prod_j D(s,s_j).
$$
This is exactly $h_t$ times the signed product after changing variable. It vanishes at both endpoints. For distinct interior nodes there are $r+1$ intervals. Denote the maximum of $|R|$ on interval $i$ by $M_i$.

**Theorem 2.** With a fixed full-removal sample and $r$ additional positive samples, the minimax error over all later queries and all inputs, divided by $B$, is between $\min_i M_i$ and $\max_i M_i$ for **any** proposed nodes. When all the peaks are equal this design is globally optimal. An equal-peak design exists. Allowing each new sample to depend on earlier responses does not reduce this deterministic worst-case error.

**Proof.** The upper bound follows from Theorem 1. A better competing design with maximum strictly below $\min_i M_i$ would require the difference of the two signed products to change sign at least $r$ times on the positive axis. After clearing the positive denominators the numerator is odd, of degree at most $2r-1$. Unless it vanishes identically it has at most $r-1$ positive roots. This proves the lower bound. If a design repeats or wastes a sample, adding informative distinct samples can only improve its best error. The case $r=0$ needs no comparison.

To see existence, use the $r+1$ interval lengths divided by the domain length as coordinates $z$ on a closed simplex. The peak values are continuous in $z$ by taking maxima on intervals parameterized by a compact unit segment. A zero-length interval has peak zero. The sum of the peaks is always positive. Divide by the sum to obtain a continuous map $P$ of the simplex into itself that respects every face. For the uniform vector $u$, apply Brouwer's fixed point theorem to the Euclidean projection of $z+u-P(z)$ onto the simplex. At a fixed point the residual $u-P(z)$ must take its maximum on every positive coordinate of $z$, by the projection inequality tested against each vertex. A zero coordinate would have residual $u_i>0$, forcing every positive coordinate to have positive residual too, contrary to the zero sum. The point is interior, so the residual is constant and thus zero. The peaks agree.

For sequential policies, follow the branch on which **every answer is zero**. This fixes a list of sample positions. For a worst subsequent query, both signed measures from Theorem 1 cause exactly that transcript. A data-dependent decoder or sampling rule cannot do better there. The same choice of fixed nodes and the linear decoder attain the bound. This argument assumes the sample policy sees only the replies and known constants. It does not cover arbitrary data-dependent metadata, randomization under an expected loss or average-case distributions of real texts.

### How to check a certificate

Use $y=\log s$, $A=\frac12\log(a/d)$ and $y_j=\log s_j$. Up to a constant the log magnitude on an interval is

$$
\log\sinh(y-A)+\log\sinh(-y)+\sum_j \log|\tanh((y-y_j)/2)|.
$$

Its derivative $\coth(y-A)+\coth y+\sum_j 1/\sinh(y-y_j)$ decreases strictly from positive to negative infinity. There is one maximum per interval. Any single interior evaluation gives a lower bound for that peak. A bracket whose endpoints have opposite derivative signs, with interval evaluation of $|R|$ inside, supplies an upper bound. Equalizing the peak heights is just a way to propose good nodes. The two bounds certify the result independently of whether that iteration converged.

The number of settings needed for a tolerance is itself a resolution choice. Compare an upper bound at one count with a lower bound at the preceding count. The exact optimal risk cannot increase with additional samples.

## What breaks at extreme precision?

If no positive lower bound on $x$ is known, let $a$ decrease to zero while keeping a fixed positive set of sample settings. For $x>0$ the full-removal sample is the integral of the constant one. As $t$ tends to zero through positive values after this limit, $h_t\to1/2$ and the product tends to magnitude one. Thus **every finite number** of additional positive samples has worst error at least $B/2$ over these sources. The predictor $F(0)/2$ at positive finite $t$ has error at most $B/2$ because $0\le f_t\le1$. At full removal the known answer is exact. The failure occurs arbitrarily close to it. An explicit complement floor, an adaptive description of extreme masses, or a restriction on the requested visibilities changes the question.

As a comparison, an anchor and $r$ power observations of $x$ span the polynomials of degree at most $r$. The same construction uses $H(z)=z^r(z-q_t)/(1-q_t z)$, with the former poles now at infinity. Its worst error at $t$ is $B h_t q_t^r$, proved by the same residue and alternation argument with $Q=1$. The comparison therefore grants power observations their **best** possible decoder.
