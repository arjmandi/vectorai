# Can we certify the returned paragraphs without trusting the numerical root finder?

[Rank screen](BOOK-ROOTS-DIRECT.md) · [Reader definition](BOOK-ROOTS.md)

Independent follow-up to the unlabeled shortcut. The two blinded calculations agreed on the order of every set returned. Five of 1,953 top-three boundaries were too close to certify with the reference residual alone. On inspection these five had identical self inputs and identical sorted multisets of the other three inputs. Keep the original stable order within each tie. Check every answer against the exact mathematical ranking using **only the proposed IDs**, the clipped inputs and their fixed weights. Use no evidence labels. The test concerns membership. Certifying the full order inside the selected set is a different task.

## An independent certificate

For one question let $j$ be the proposed final member and $G$ every address with the same self bias and the same multiset of three other biases. The three other weights are identical. Therefore $T_i(x)$ is identical for every $i\in G$, at every $x$. Propose two real thresholds $a<b$ bracketing the solution of $j$, using a single approximate scalar root. The root finder is free to err because all subsequent tests are independent. Require

* $T_j(a)>a$ and $T_j(b)<b$;
* every selected member outside $G$ satisfies $T_i(b)>b$;
* every omitted member outside $G$ satisfies $T_i(a)<a$; and
* the chosen members of $G$ are the initial segment in stable address order.

These tests imply that all of $G$ lie strictly between the thresholds, all selected outsiders above the upper threshold and all omitted outsiders below the lower one. Strict monotonicity of $x-T_i(x)$ proves the result simultaneously for all addresses. The comparator need never solve for the outsiders' equilibria. Use $k=3$ and $k=32$ and require success on every request. A failing assertion is an unresolved certificate and must be investigated.

## Numerical basis of the check

Inputs are **the actual stored binary32 weights and clipped biases**. Use $0.45$ as a real constant. The following absolute error allowance applies to binary64 with round-to-nearest arithmetic. It does not need any particular accuracy from a transcendental library.

At a threshold $t\in[-1,1]$ set $x=b_i+0.45t$. Then $|x|\le2.95$. Evaluate $e^{2|x|}$ by computing the degree-16 Taylor polynomial of $e^r$ at $r=|x|/4\le0.7375$, using the recurrence $p\gets1+(r/j)p$ for $j=16,\ldots,1$ from $p=1$. Square three times. Form $\operatorname{sign}(x)(1-2/(1+p^8))$. Use this for each address before gathering edges.

* The absolute argument error from conversion of $0.45$, its multiplication and the addition is below $10^{-15}$. The hyperbolic tangent is 1-Lipschitz. It suffices to bound the remaining computations at that rounded argument. If its sign changes, the same Lipschitz bound applies.
* The Taylor remainder is at most $e^{0.74}0.74^{17}/17!<4\cdot10^{-17}$. Every term is nonnegative. On any path through the recurrence there are at most 48 rounded operations, giving relative error below $6\cdot10^{-15}$ for $u=2^{-53}$. Division by 4 is exact for these inputs. The smallest nonzero binary32 magnitude divided by 4 is normal in binary64, and the chosen thresholds come from binary64 approximations with moderate exponents. Require every nonzero scaled argument to exceed $10^{-200}$.
* Combining this error eight times with the three squaring steps, including their repeated roundings, gives relative error below $6\cdot10^{-14}$ in the exponential. The rational transform has relative-input to absolute-output amplification $2p^8/(1+p^8)^2\le1/2$. Its operations add less than $2\cdot10^{-15}$ absolute error. Four weighted terms with positive weights summing to at most one and a final subtraction of a threshold increase the total error to less than $10^{-12}$. Demand **more than** $10^{-12}$ of slack on every strict comparison.

The certificate is conditional on the specified arithmetic. It proves the exact ranking at the supplied biases independently of the direct reduction used to propose it. It makes no claim that real-valued embeddings equal their quantized representation, or that matching this ranking ensures its semantic quality. The extra verification pass is charged separately from the original shortlist operation.
