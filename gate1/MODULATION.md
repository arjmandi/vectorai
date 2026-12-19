# Can the text be carried by interaction strengths alone?

**Exploratory representation study.** The first ring had a fitted input map, a fitted bias and one shared dense feedback matrix per collection. A real problem with that parameterization is trying to fit thousands of abrupt changes through a fixed bank of position frequencies. This variant replaces it with a binary field of coefficients controlling how channels interact. There is still a single coupled continuous system. A second model does not approximate its solution. Use the same fixed eight-step RK4 rule.

## A learned equation family and a compact inverse

Group four consecutive 24-channel states into a single 96-dimensional vector per site of a periodic ring. Pad the final site with zeros for computing the writer's proposal. In evaluation keep only the actual $N$ statements. A 32-byte header gives $N$, format, selected family, bit count and integrity metadata. Use the remaining bits to store the signs of **rank-one feedback terms**. Each site receives 18 or 19 signs at the named rates. Absent trailing signs are zero. Spread the extras periodically by cumulative floor differences, using no address map. There is no stored word, question, value, hidden-state table or message lookup. The number of coefficients grows with available bytes. At a constant rate this is linear in length. We make no sublinear asymptotic claim.

With cyclic site shift $S$ and channel shift $P$, write $c_j$ for the signs at one site and $\rho=(I+0.125(S-S^\top))c$. At each time use

$$
\begin{aligned}
z &= \tanh[(I+0.125S-0.0625 S^\top)h],\\
h_j(0)&=0,\\
\dot h_j &= b-0.7h_j+0.17[(P-P^\top)h]_j+0.09[(S-S^\top)h]_j\\
 &\quad + [M+U\,\mathrm{diag}(\rho_j)V] z_j.
\end{aligned}
$$

The global public weights are $M\in\mathbb R^{96\times96}$, $U\in\mathbb R^{96\times19}$, $V\in\mathbb R^{19\times96}$ and $b\in\mathbb R^{96}$. Every text, including both members of the [matched experiment](PAIRS.md), uses the same fixed public family for each loss. Count its parameters separately, also report one-off totals. The decoder reconstructs the trajectory from $h(1)$. Any acquired semantic advantage could depend on this public prior and spatially varying coefficients. It would not imply the success of the original single-matrix model.

The [Lipschitz and skew proofs](THEORY.md) apply with $\|A\|\le\|M\|+1.25\|U\|\|V\|$ and $\|G\|\le1.1875$. At zero the nonlinear part vanishes, and **every text has exactly the same initial derivative $b$**. Dependence on the document enters through the recurrent dynamics. If two sign fields differ by $\Delta\rho$, their difference in second derivative at zero at site $j$ is $(1+0.125-0.0625)\,U\,\mathrm{diag}(\Delta\rho_j)V b$. This gives a direct check that fitted interactions have an effect. Setting $U=0$ removes every text-specific parameter other than length. Shuffling the recovered coefficient positions tests alignment.

## Comparisons

Train on MiniLM states of the original training texts only. A writer network proposes signs from the collection's hidden states. It is absent from the reader. Refine them using only the actual trajectory objective without questions, answer labels, support marks or source-word targets. A static direct map with comparable shared decoder size and identical sign count receives the same spatially mixed coefficients. Fit both using a global squared-error objective and a separate objective that also charges errors in role and polarity logits from the frozen training decoder. Include both projections of performance even if the answer and state optima conflict.

The primary study's 2% caps also apply here. Compare to the original controls, higher-resolution radix quantization, the fully charged specialized transfer code where relevant and the first equation. Require actual evidence for meaning and measure the paired changes on the new scenes. Use an isolated reader and independently verify the numerical endpoints. Do not select any design based on grades on the new scenes. Secondary exploratory results cannot substitute for the original seven comparisons.
