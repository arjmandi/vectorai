# A scalar stopping test with a changing fallback

[Test plan and references](SEPARATOR.md) · [Definitions and first upper bound](CEILING-PROOF.md)

## 1. Moving the comparison threshold

Work at a fixed state of the earlier [hidden-source model](CEILING-PROOF.md#1-which-two-numbers-survive-a-purchase). The best already inspected reward in units of unnormalized probability is $b$. Among unopened answers let $a_j=B$ be largest and assume $B>b$. Let
$$
B_2=\max(\{b\}\cup\{a_i:i\ne j\}),\qquad B_2\le t\le B .
$$
Allow ties, choosing the first maximizer. If the paid incumbent is already at least as high as every $a_i$, use $B_2=B=b$ and omit $j$ and its special terms.

Consider an adaptive strategy that eventually inspects a random set $A$. If $j$ is never inspected, the maximum unpaid value stays at $B$. If it is inspected, every remaining unpaid value is at most $t$. Either way the terminal numerator is at most
$$
B+\sum_{i\in A}(Y_i-t)_+ + {\bf1}\{j\in A\}(t-B).
$$
Here $Y_i$ incorporates the better of the two answers after observing $i$. Under the independent law $\nu$, whether we inspect $i$ is independent of its own response. The expected positive parts can therefore be replaced by their means when summing over inspections. Let
$$
x_i(t)=h_i(t)+{\bf1}\{i=j\}(t-B),\qquad h_i(t)=E_\nu[(Y_i-t)_+] .
$$
All $x_i(t)$ are nonnegative since $t+h_j(t)\ge E Y_j\ge a_j$. With the [path cost lower bound](CEILING-PROOF.md#2-a-lower-price-for-every-realized-search-path),
$$
0\le F_S(z,b)-B
\le \min_{B_2\le t\le B}\max_{A\subseteq S}\{x(A,t)-f(A)\},
\qquad x(A,t)=\sum_{i\in A}x_i(t).
$$
At $t=B$ this is the earlier sufficient test. Other $t$ can recognize danger in opening the current leader. This mathematical argument prices the expected reward of the final answer. It does not award credit for the mere inclusion of an answer in the inspected set.

## 2. What is the strongest independent price test?

A nonnegative vector $x$ is feasible when $x(A)\le f(A)$ for every subset. At each address we may form a transformed reward $W_i$ depending only on its own independent draw. Require
$$
E W_i\ge a_i,\qquad E(Y_i-W_i)_+\le x_i .
$$
Then $J=E_\nu\max(b,\max_i W_i)$ is an upper value. To prove this, if the policy finally uses an unread site $i$, the event of that choice is independent of $X_i$ under $\nu$. Its contribution $a_i$ can be bounded above in expectation by replacing it with $W_i$. For inspected items charge any excess $(Y_i-W_i)_+$ to that inspection, whether or not its reply was returned. Their total expected excess is bounded by the expected path payment. This proof applies even if some prices exceed the site's mean reward.

### The two scalar limits on each possible reply

For fixed $x$, take $r_i\ge a_i$ solving $h_i(r_i)=\min(x_i,h_i(a_i))$. Use the largest reward if the right side is zero. Then choose the **smallest** $l_i\in[0,a_i]$ such that
$$
W_i=\max(l_i,\min(Y_i,r_i)),\qquad E W_i\ge a_i.
$$
This is feasible by continuity. For every $v\ge0$,
$$
E\max(v,W_i)=\max\{v,a_i,v+h_i(v)-x_i\}.
$$
For $l_i\le v\le r_i$ this follows by capping the tail at $r_i$ and canceling its lost expectation. If $x_i>h_i(a_i)$ then $W_i=a_i$ almost surely and the last term never improves the maximum. Below a positive lower limit the expectation equals $a_i$ by continuity and minimality of $l_i$. Above the upper limit the value is $v$. These facts establish the formula including atoms.

Any other admissible local reward has expectation against the constant rival $v$ at least this large. The first two terms are immediate. For the third, compare with $\max(v,Y_i)$, whose expectation can have fallen by at most $E(Y_i-W_i)_+$. Conditioning on all other independent outputs and replacing sites one by one proves **joint** optimality at those fixed charges. This is a reward version of a two-sided independent inspection bound, allowing $a_i<E Y_i$.

### Characterization of a zero upper excess

**There are feasible independent prices and local transformed rewards giving exactly $B$ if and only if there is a feasible $x(t)$ from §1.**

For sufficiency, suppose the charges in §1 are feasible. Every rival can be capped at $t$ while keeping mean at least its cheap value. One explicit choice for $i\ne j$ is $\max(a_i,\min(Y_i,t))$. For $j$ use the two-sided construction with $x_j=t+h_j(t)-a_j$. The preceding identity gives $E\max(t,W_j)=a_j$ while $E W_j\ge a_j$. Thus $W_j\ge t$ almost surely and its mean is $a_j$. It dominates every rival, giving $J=B$. When $b$ leads, simply cap all the alternatives at $b$ with lower limits $a_i$.

Conversely, if $J=B=a_j$, the mean of $W_j$ must be exactly $B$ and $W_j$ must dominate every rival and $b$ almost surely. By independence and finite support, the largest possible value of any rival is at most the smallest possible $W_j$. A number $t$ separating those supports and at least $b$ lies in $[B_2,B]$. For any rival $x_i\ge E(Y_i-W_i)_+\ge h_i(t)$. For the leader
$$
x_j\ge E(Y_j-W_j)_+
    = E\max(Y_j,W_j)-B\ge t+h_j(t)-B .
$$
The vector $x(t)$ is componentwise no larger than the feasible vector and is itself feasible. If $b$ leads, all local rewards must be bounded by $b$ instead, giving the original comparison. This result is an equivalence **within the indicated class of upper bounds**. The adaptive optimum can favor stopping even when the certificate is inconclusive.

## 3. A certificate valid at every current mass

Write $C_A=\sum_{i\in A}c_i$ and $P_A=\sum_{\{i,k\}\subseteq A}\max(c_i d_k,c_k d_i)$. Test
$$
L(t)=\max_{A\ne\varnothing}\frac{x(A,t)+\lambda P_A}{C_A},
\qquad
L_*=\min_{B_2\le t\le B}L(t).
$$
Then stopping is certified exactly when $\lambda z\ge L_*$. This follows by rearranging $x(A,t)\le f(A)$. The minimizer is independent of $z$. This normalization finds the smallest mass required for a certificate. Away from the zero condition it need not minimize the unscaled upper excess in §1.

$L$ is a convex piecewise linear function. Its slopes are bounded in magnitude by $1/\min c_i$. With equal unit fees, the [tree calculation](CEILING-PROOF.md#5-all-cardinalities-and-every-current-density-in-one-scan) maximizes the numerator for every size in $O(n\log n)$ after evaluating the $n$ expected excesses. The only change is the linear coefficient for the current favorite. Its output gives a maximizing subset $A$ at $t$.

**Slope oracle.** Inside that subset the sum of right derivatives of the $h_i$ is $-\sum_{i\in A}\Pr(Y_i>t)$. Add one if the leader is in the subset, and divide by $C_A$. Using the current value and this slope gives a supporting line for the complete maximum even at a tie. Every chosen line is a global lower bound.

**Solving and checking.** If the left endpoint has a nonnegative supporting slope, use it. If the right endpoint has a nonpositive supporting slope, use it. Otherwise retain a negative slope from the left and a positive slope from the right. Their intersection lies between the two sample points. Its height bounds the minimum from below. Evaluate the function at the intersection. Equality certifies the optimum. A horizontal new support also certifies it. Otherwise replace the line of matching sign and repeat. When the error is strictly positive the new line was not previously active in this bracket. Indeed the retained negative and positive lines are respectively the strongest previously retained lines at and to the right of the left sample, and at and to the left of the right sample, on the current bracket. A replacement has a strictly better value at the intersection and dominates the line it replaces throughout the new bracket. The number of affine pieces is finite. Thus exact rational arithmetic terminates after finitely many calls.

A final witness contains the proposed $t$, the value and at most two supports. To check a support, its recorded subset and origin suffice to compute its affine lower bound. It need not be the maximizing subset at that origin. The minimum over the interval of the maximum of the one or two lower lines must equal the supplied value. Only a **single** maximization over subsets at the proposed minimum is then needed for the matching upper bound. The proof does not depend on the path taken to find the witness.

For a fixed numerical budget, bisection on the sign of a support also works. Evaluating at the midpoint of the bracket remaining after $m$ bisections gives an upper error of at most $(B-B_2)/(2^{m+1}\min c_i)$. A feasible upper value of $L$ suffices for a safe stop. Failure to reach the lower threshold with those many steps is inconclusive.
