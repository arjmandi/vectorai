# When evolution cannot change the first choice

A test of the **continuous** [relation equation](relation-law.md) from the paid packet. On the [development date swaps](counter-screen.md) it recognizes 103 of 124 edited occurrences at 896 B and 14 of 124 at 768 B. All retain their initial winner. The remaining occurrences also had no flips in the deployed numerical run. The test makes no assertion about those cases. It can miss many stable positions.

[Implementation](margin_law.py) · [Evaluation](margin_report.py) · [Inputs regenerated with hash checks](counter_packets.py) · [Observed counts](margin-result.json) · [Small tests](test_margin.py)

## A sufficient comparison

For one row fix the unique initial winner $a$ and any valid competitor $b$. Write $L_i$ for the paid sign log likelihoods, $\pi_i$ for the public frequency probabilities and $n_g$ for the number of occurrences of the same region including this row. Every state is a probability vector. Its leave-one-out counts are between zero and $n_g-1$. With concentration $\alpha$ the initial likelihood and worst count contribution give this lower bound on the logit advantage, before attention.

$$
R_{iab} = L_{ia}-L_{ib}+
 \log\max(\alpha\pi_{ia},10^{-30})
 -\log\max(\alpha\pi_{ib}+n_g-1,10^{-30}).
$$

Suppose $U_{iab}$ bounds the attention logit advantage of **the competitor** over the initial winner throughout the product simplex. If $R_{iab}>U_{iab}$ for every other candidate the initial winner remains first at **every finite depth**. Indeed, the softmax target $P(q)$ gives $P_{ia}(q)>P_{ib}(q)$ everywhere. With $z=q_{ia}-q_{ib}$, the exact expression

$$
z(t)=e^{-t}z(0)+\int_0^t e^{s-t}\big(P_{ia}(q(s))-P_{ib}(q(s))\big)\,ds
$$

is positive. The comparison applies to an arbitrary number of heads and arbitrary attention weights satisfying the stated bound. It concerns a first-choice label, so it cannot establish equality of the soft states, their contextual lift or a later QA response.

## Bounding a non-gradient message

Let $v_k$ be the 64-channel public value vector of any alternative in any region appearing in the decoded packet. A probability mixture of candidate directions followed by one softmax head gives a convex combination of the corresponding value blocks $v_{kh}$. The concatenated head output $u$ therefore satisfies

$$
w^\top u \le S(w)=\sum_h\max_k w_h^\top v_{kh}.
$$

This bound allows every head to use a different best source. It ignores query-key restrictions and even the exclusion of the current row. That relaxation makes the test conservative.

The emitted message before scaling is $E u+D\tanh(Au+c)$. Set $\delta=e_{ib}-e_{ia}$ and $d=D^\top\delta$. One upper bound is $\lambda(S(E^\top\delta)+\|d\|_1)/\sqrt{96}$, with $\lambda=0.7$. For a tighter one first bound each preactivation by $r_j=\max(c_j+S(A_j),-c_j+S(-A_j))$ in absolute value. For each $s_j$ on the grid 0, 0.01, …, 1 compute the worst absolute error $\epsilon_j$ of $\tanh y-s_j y$ on $[-r_j,r_j]$. By oddness and differentiation it suffices to check $r_j$ and the smaller of $r_j$ and $\operatorname{atanh}\sqrt{1-s_j}$, with slope zero using the endpoint. Choose a slope minimizing this maximum. Another valid bound is

$$
\frac{\lambda}{\sqrt{96}}\Big(
S(E^\top\delta+A^\top(s\odot d))+(s\odot d)^\top c+
 |d|^\top \epsilon\Big).
$$

Take the smaller bound. The code first tries coordinate ranges, an outer box of the same convex hull. It computes the block support exactly in floating point where tightening could change the decision. For the zero slope the implementation also considers an interior point, leaving the endpoint maximum unchanged.

## Measurements and limitations

Across seven development collections in both orders, each rate has 7,288 positions, of which 124 belong to transposed year pieces. The candidate sets and the public directions come entirely from the decoded record and shared arrays. The evaluator accesses the changed indices only when tabulating the result. It checks every packet hash against the earlier screening run.

| Bytes | Scope | Count-only law, attention disabled | Simple bound | Combined bound | Observed field changes from prior |
|---|---|---:|---:|---:|---:|
| 768 | 124 edited | 122 | 13 | 14 | 0 |
| 768 | 7,288 total | 5,980 | 393 | 454 | 113 |
| 896 | 124 edited | 124 | 102 | 103 | 0 |
| 896 | 7,288 total | 7,224 | 4,197 | 4,402 | 0 |

No tested protected winner flipped at the numerical endpoint. No protected position was wrong here. The proof does not require the winner to be correct. It would also protect a mistaken initial choice. At 768 B two initial choices differ between float64 and float32, both outside the protected set. The mathematical implication is exact. Counts are numerical evaluations with a $10^{-5}$ logit buffer in float64, without directed rounding. No general conclusion follows from an unprotected row. In particular, declaring 7,288 minus 454 rows to be recoverable by dynamics would be incorrect. The large gap between the count-only and full bounds motivates a more local support calculation.
