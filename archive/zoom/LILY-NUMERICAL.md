# Can we compute posterior F1 for every answer length from a short record?

[Question](LILY.md) · [Earlier continuous visibility problem](JASMINE-MATH.md)

For positive integer reply lengths $a$ up to $A$ and arbitrary positive reference length $b$ use a Cauchy kernel with entries $1/(a+b)$. Start with $P_0(x)=1$ and choose positive integer pivots $p_j$. Write

$$
 \phi_j(x)=\frac{\sqrt{2p_j}}{x+p_j}P_{j-1}(x),\qquad
 P_j(x)=P_{j-1}(x)\frac{x-p_j}{x+p_j}.
$$

Approximate the kernel by the sum of products $\phi_j(a)\phi_j(b)$. Show the exact residual, permanence of previously written coordinates, an error bound at all reference lengths, and how to localize the worst integer query without generating the entire field. Keep the **signed** recurrence. Verify small cases by enumeration and rational arithmetic. The square roots cancel from products. At zero reference length every occurrence target is zero.

Compare an expanding list of pivots with linear spacing, logarithmic spacing and the best ordinary piecewise-linear interpolation between the listed log-spaced lengths at the same sample count. Start the expanding list at the integer square root of the maximum requested length. Next choose a query at the largest exact remaining absolute product. Take the smaller maximizer in ties. For interpolation report the actual worst error over all integer queries and positive reference lengths. Give exact up-to-rounding relative and absolute guarantees and distinguish them from the error of predicted moments.

Report $A=128$, $1{,}024$ and $10^{12}$. Use 1 through at least 24 pivots, plus longer records until reaching a worst-case relative error of $10^{-6}$ or 128 coordinates. Test the bound checked in integer arithmetic against a separate exhaustive implementation for modest lengths. Include finite precision effects when storing moment coefficients. Check how often numerical and statistical approximations change the chosen answer on synthetic cases with random correlated answers and lengths, including abstentions. The training plan will be fixed separately after this numerical check. No real answer labels enter this stage.
