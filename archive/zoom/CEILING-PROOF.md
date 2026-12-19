# An upper bound for the value of reading again

[Motivation and connections to the literature](CEILING.md) · [One observation model](THEORY.md#148-predicting-what-an-answer-will-be-worth-before-reading-it) · [Inclusion reward](THEORY.md#654-a-scalar-information-state-for-any-sequence-of-paid-observations)

**Main result.** Under the finite conditional model below we can sometimes certify that *every* further search has nonpositive net value. For equal fees a single sorted tree with $O(n\log n)$ work and $O(n)$ storage gives the certificate for **every** possible current normalizing mass at a fixed incumbent. It also recovers a maximizing subset for each possible number of checks. A second calculation gives a continuous upper bound on the amount any additional search could earn. It is optimal within a specified family of independent prices. It can still be strictly above the true sequential value.

## 1. Which two numbers survive a purchase?

At most one of $n$ candidates is the annotated source. Its prior is $p_i$ and $1-\sum p_i$ is the probability that none is. A paid observation $X_i$ has a finite distribution $P_i$ when $i$ is correct and $N_i>0$ otherwise. Replies are conditionally independent given the source. A reward is zero for returning the wrong address. At the correct address it can be any nonnegative bounded function of the reported answer, with conditional mean depending only on the local observation and the initial data. This includes supported word overlap with a bonus for the correct passage.

A cheap estimate exists at each address. Let $a_i$ be its initial conditional mean times $p_i$. After inspection keep the better conditional mean of that estimate and the new answer, and multiply by $p_i L_i(X_i)$, where $L_i=P_i/N_i$. Denote this last number by $Y_i$. In particular $E_{N_i}Y_i\ge a_i$. Zero prior masses can be deleted. Each inspection costs $\lambda c_i$, with $\lambda\ge0$ and $c_i>0$, and each address can be inspected at most once.

Use $\nu=\prod_i N_i$ as a reference measure. Write $S$ for the remaining addresses, $b$ for the largest observed $Y_i$ (zero initially), and
$$
z=1+\sum_{i\notin S}\delta_i,\qquad \delta_i=p_i(L_i-1).
$$
The joint density of the replies seen so far relative to $\nu$ equals $z$. This follows by summing over the missing case and every possible source. A policy's choices based on past replies cancel from the density ratio. The contribution from any unread address to the numerator remains its prior. Stopping returns the best of the observed and unobserved numerators,
$$
B_S(b)=\max(\{b\}\cup\{a_i:i\in S\}).
$$
At positive density the expected reward is $B_S(b)/z$. Keep the corresponding address and span separately for output.

Let $F_S(z,b)$ be the optimal future reward less future charges, multiplied by $z$. Then
$$
F_S(z,b)=\max\left\{B_S(b),\
 \max_{i\in S}\left[-\lambda c_i z+E_{N_i}F_{S-i}(z+\delta_i,\max(b,Y_i))\right]\right\}.
$$
The boundary is $F_\varnothing=b$. Indeed, under the observation model the probability of outcome $x$ is $N_i(x)(z+\delta_i(x))/z$. Multiplication by $z$ cancels the next normalizer. At a reachable zero-density history every possible numerator is zero. Such a branch contributes zero. The initial state is $(1,0)$. The position and time of a past observation are irrelevant once the remaining set and the two scalars are fixed. The set still has exponentially many possibilities.

### Differential interpretation

For each fixed decision tree that also fixes the terminal answer, the transformed reward is affine in $z,b$. Its slope in $z$ is minus the price times its expected remaining work under $\nu$. Its slope in $b$ is the probability under $\nu$ of choosing the incumbent already in hand at the root of this subtree. Choices at different input states may be optimized over the same finite collection of trees. Therefore $F_S$ is convex, piecewise affine and has almost-everywhere partial derivatives
$$
\partial_z F_S=-\lambda E_\nu[\text{future work}],\qquad
\partial_b F_S=\Pr_\nu(\text{initial incumbent returned}).
$$
The gradient is bounded in absolute value by $(\lambda\sum_{i\in S}c_i,1)$. These observations define an extension of the recursion even at formal states that do not occur. Ties use the extreme optimal slopes for one-sided derivatives. The derivative in price at the initial state, when unique, instead gives negative expected work under the **actual model**.

For fixed $S,z$ the excess over stopping is nondecreasing until $b$ reaches the best unopened $a_i$ and nonincreasing thereafter. This follows by subtracting a function of slope zero and then one. Thus the set of incumbents where further observation is strictly profitable is an interval, possibly empty. These intervals shrink as $z$ increases. Merely buying the right address in an otherwise good policy can still be unprofitable if the returned answer is poor.

## 2. A lower price for every realized search path

At the current state set $d_i=-\min\delta_i\ge0$. The starting $z$ satisfies $z\ge\sum_{i\in S}d_i$. All subsequent expectations in this proof use the independent law $\nu$. A payment when the current density is $w$ contributes $\lambda c_i w$ inside that expectation. If an ordered path opens exactly $A$, the density before each purchase is at least $z$ minus the sum of earlier $d_j$. Hence total transformed payment is at least
$$
f(A)=\lambda\left[z\sum_{i\in A}c_i-\sum_{\{i,j\}\subseteq A}\max(c_i d_j,c_j d_i)\right].
$$
The pair sum counts each unordered pair once. Sorting by decreasing $d_i/c_i$ realizes the minimum of the path bounds for that set. All terms in the ordered payment lower bound are nonnegative. Submodularity follows from the nonpositive pair coefficients. Inserting a large possible decrease early may make this lower bound fall when including an extra address. The proof does not need monotonicity.

At the current stopping value $B=B_S(b)$ define
$$
h_i(t)=E_\nu[(Y_i-t)_+],\qquad
D(t)=\max_{A\subseteq S}\left\{\sum_{i\in A} h_i(t)-f(A)\right\}.
$$
The empty set gives zero. Terminal reward on any path is at most $B+\sum_{i\in A}(Y_i-B)_+$. The event that $i$ is inspected is independent of its own unseen reply under $\nu$. Consequently
$$
0\le F_S(z,b)-B\le D(B).
$$
In particular **$D(B)=0$ certifies stopping**. The implication is one way. This comparison accounts even for searches that first buy information with a negative immediate value.

## 3. A tighter upper bound that handles competition

Let $x_i\ge0$ be fixed inspection prices such that $x(A)\le f(A)$ for every subset, where $x(A)$ denotes a sum. For the upper problem retain the outside option $B$ throughout, and make only paid rewards $Y_i$ available as additions. This is an upper problem because every originally unpaid score was at most $B$, and its total transformed cost is at most the cost on the same path. We may limit $x_i$ to $h_i(0)$ when optimizing this upper bound. Any higher charge makes that item immediately unprofitable even with no incumbent. Under $\nu$ its inspection gives no information about its independent rivals.

For each item set a cap $r_i\ge0$ with $h_i(r_i)=x_i$. When $x_i=0$ we may use the largest possible $Y_i$ or any larger value. Put $W_i=\min(Y_i,r_i)$. The exact optimum of the upper problem is
$$
J(x)=E_\nu\max(\{B\}\cup\{W_i:i\in S\}).
$$

**Proof.** Any terminal reward is at most the maximum of the capped rewards or $B$ plus $\sum_{i\in A}(Y_i-r_i)_+$. In expectation the last term cancels the charges. Conversely inspect in decreasing order of caps, stopping when the best reward seen including $B$ is at least the largest remaining cap. If an inspected value strictly exceeds its cap, that item terminates the search and wins. No earlier value was above its own cap. Every uninspected capped value is below or tied with the final capped maximum. The bound is attained path by path before replacing the excesses by their expectations. This is the independent reservation rule, with the [covered call interpretation](https://arxiv.org/abs/1603.07682).

### Best independent prices

Lower a common threshold $t$ continuously from above every reward toward zero. At each unfrozen index set $x_i=h_i(t)$. At a first tight constraint $x(A)=f(A)$ involving an unfrozen item, freeze all members of all such sets at their current prices and record their cap $t$. Include any initially tight sets at the starting threshold. Continue on the others, ending at cap zero for any remainder.

This maintains feasibility by continuity. The union of tight sets is tight because $x$ is additive, $f$ submodular and the inequalities hold on their union and intersection. Each distinct positive cap therefore ends a block whose cumulative prefix is tight. The procedure stops after finitely many freezes. It allows items with zero price or a distribution concentrated at a single point.

**Optimality.** Let $x'$ be any other feasible price vector. Order the positive caps larger than $B$ decreasingly. Within a tied block sort by increasing $x'_i-x_i$. At each block end the cumulative change is nonpositive by tightness. The partial sums inside the block are bounded above by linear interpolation of the sums at its two ends, so they too are nonpositive. Apply the reservation strategy of $x$ in this order. Its opening probabilities $q_i$ are nonincreasing along the list, as the strategy only inspects prefixes. Remaining items have zero probability. Summation by parts gives
$$
\sum_i q_i(x'_i-x_i)\le0 .
$$
The same strategy earns at least as much at $x'$ as at $x$. Optimizing at $x'$ cannot lower that reward. This proves $J(x)=\min_{x'}J(x')$. This optimum is **over these independent lower prices**, not over all possible upper bounds.

### A short certificate

It suffices to check a feasible $x$, the scalar excess equations, and tightness of the cumulative prefixes for all positive caps. One can verify feasibility without enumerating every subset using the calculation in §5 for equal fees. For other positive fees, testing the maximum violation is a cut problem. Write $u_i$ for the inclusion bit and $w_{ij}=\lambda\max(c_i d_j,c_j d_i)$. The violation has pair term $w_{ij}u_i u_j=w_{ij}(u_i+u_j-|u_i-u_j|)/2$. The linear terms can be represented by edges to the two terminals, with an additive constant. The remaining cut capacities $w_{ij}/2$ are nonnegative.

## 4. Recover a field from one-dimensional excess calculations

For any $t\ge0$ the frozen prices satisfy
$$
D(t)=\sum_i(h_i(t)-x_i)_+=\sum_i E_\nu[(W_i-t)_+].
$$
The sum on the right bounds every candidate in $D$ by feasibility. It is attained at the tight set $\{i:r_i>t\}$, using the empty set if necessary. A zero-priced item whose cap lies above its maximum still obeys this identity.

Write $s_i(t)=\Pr(W_i>t)$, $H(t)=\sum_i s_i(t)$ and $K(t)=1-\prod_i(1-s_i(t))$. Then
$$
D'(t)=-H(t),\qquad
J(x)-B=\int_B^\infty K(t)\,dt\le D(B).
$$
Derivatives here hold almost everywhere. At fixed prices the derivative of this last integral with respect to the incumbent is $-K(B)$ at continuity points. For a finite distribution no entire price construction is needed to evaluate a slice. At non-knot values any maximizing subset in $D(t)$ includes each item with $r_i>t$ and positive survival and excludes items with $r_i<t$ and positive uncapped survival. This follows from equality in the positive-part bound. Artificial extra ties on zero-survival items leave the product unchanged.

When $D(B)>0$ set $u=D(B)-D(t)$. Then
$$
J(x)-B=\int_0^{D(B)}\frac{K(t(u))}{H(t(u))}\,du .
$$
Zero-mass regions can be skipped. This ratio lies in $[1/n,1]$ and is nondecreasing. To see the latter, fix all survival probabilities except $s_i$, let $Q=\prod_{j\ne i}(1-s_j)$ and $T=\sum_{j\ne i}s_j$. The sign of the partial derivative with respect to $s_i$ is the sign of $QT-(1-Q)\le0$. Indeed $QT$ is bounded above by the chance of exactly one success among the other indicators. All $s_i$ decrease with $t$. The monotone integral on $m$ equal intervals in $u$ therefore has a left-right gap of at most
$$
D(B)(1-1/n)/m.
$$
This uses the inward endpoint values and one common convention for internal ties. At zero excess the integral is zero. Exact finite integration at the jumps remains a strong competitor. The numerical guarantee does not bound the gap to the original problem.

## 5. All cardinalities and every current density in one scan

Take unit fees, absorbing a common amount into $\lambda$. Sort the items by increasing $w_i=\lambda d_i$. For fixed threshold $t$ put $v_i=h_i(t)$. For every cardinality $k$ first maximize
$$
T_k=\max_{|A|=k}\left\{\sum_{i\in A}v_i+
              \sum_{\{i,j\}\subseteq A}\max(w_i,w_j)\right\}.
$$
Here $T_0=0$ and $D(t)=\max_k(T_k-\lambda zk)$. A new item of weight $w$ and value $v$ changes the old table by
$$
T'_k=\max(T_k,T_{k-1}+v+(k-1)w).
$$
This alone gives a quadratic algorithm. But subtracting $\binom{k}{2}w$ from each entry gives the simpler update
$$
R'_k=\max(R_k,R_{k-1}+v).
$$
The old differences of $R$ are nonincreasing. They start empty, and increasing $w$ decreases the $k$th difference by $(k-1)\Delta w$, which preserves this property. The update simply inserts $v$ into the decreasing list of differences. Keep earlier entries first at a tie. Every prefix of the resulting item permutation attains the maximum at its own size. The induction follows by retaining the old prefix before the insertion and adding the new item to the previous shorter prefix after it.

Store instead $a_k=T_k-T_{k-1}$. Locate the first rank $j$ with $a_j-(j-1)w<v$ or append. Insert $v+(j-1)w$ there, and add $w$ to all later entries. A balanced tree storing subtree counts and lazy additions supports these operations in $O(\log n)$ worst-case time. Sorting, building, and then traversing the tree for all prefix totals costs $O(n\log n)$ time and $O(n)$ memory after the $v_i$ are available. At a fixed threshold all input distributions with $m$ finite outcomes each can be read in $O(nm)$ time.

**Continuous density.** The upper hull of the lines $T_k-\lambda kz$ gives the maximum for every $z$ in a further linear scan of the intercepts in slope order. In particular at the actual incumbent, if $\lambda>0$, the sufficient stopping condition is exactly
$$
 z\ \ge\ \max_{1\le k\le n}\frac{T_k}{k\lambda}.
$$
In this formula the comparison is with the sufficient certificate, not a necessary condition on the true value. When $\lambda=0$ check directly whether every excess is zero. The tree comparison treats the inputs as exact numbers. A floating-point implementation needs a separate rounding analysis before it can certify a close decision.
