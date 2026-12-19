# Can we reconcile scores at overlapping intervals?

[Design](GARDENIA.md) · [Measured addresses](GARDENIA-READ.md) · [What interval questions reveal](THEORY.md#924-what-is-observed-by-interval-questions)

Let $A_{IJ}$ be one exactly when $J$ is wholly contained in $I$. Use an interval family closed under subintervals of **cells**, present in each scope and partitioned by physical passage. The observations $u$ attempt to predict the probability of a complete quotation in each measured interval. The mutually exclusive labels predict its minimal enclosing cell interval. Use a probability vector $p$ on these minimal intervals, with residual mass available for no measured occurrence. A direct forecast $r$ may be included on the latter, mutually exclusive coordinates. The constrained dynamics are

$$
 \dot p+N_C(p)\ni A^\top(u-Ap)+\lambda(r-p),
 \qquad C=\{p\ge0,\ \sum p\le1\}.
$$

With $\lambda=0$ this is projection of the possibly inconsistent utilities onto the set of feasible utilities. For $\lambda>0$ the two measurements are reconciled. The negative mixed difference applied to $u$ is a useful diagnostic even when it contains negative entries. Throwing those negatives away and renormalizing must be a control. Another control will use the measured $u$ directly to evaluate candidate screens, retaining signed effects.

## Numerical experiment before using fitted scores

Implement the incidence and transpose products and the mixed inverse. Compute the unique steady state with a projected first-order method accelerated using explicit bounds on the singular values. A small support permits a direct restricted system solve with a check of **all** coordinates. Keep a computable global projection gap, a bound on the loss relative to any coherent target and a bound on the remaining error in the probability vector. These are bounds about a fixed numerical objective. They do not prove downstream improvement.

Check arbitrary cell gaps and passage breaks, the transpose identity and mixed inverse. For small problems enumerate all supports with and without a binding sum and compare optima for both raw and combined observations. Include constant, exactly coherent, adversarial and uninformative inputs. Use planted distributions for large checks, report the cost of the forward map and solution along with certificate sizes, and test at least 100,000 unknowns at sparse addresses. Test both direct mass error and the Brier score over all observations. Keep numerical tests separate from judgments about retrieval. A coverage or quality comparison requires separate direct controls on the same book observations.
