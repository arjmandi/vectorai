# Four ways to change the dynamics without adding text-specific parameters

**A learned family of equations.** The previous [pure attention experiment](../NONLOCAL-TEST.md) writes a few global matrices per text and uses a common positional start. The present family puts the varying coefficients inside a nonlinear, driven self-attention equation with a shared prior. This is a separate architecture. Any advantage may come from the prior, rate allocation, representation family or choice of application. Report those contributors separately.

## The record

At a fixed cap $C$ the writer receives $N$ contextual states in 24 channels. Pad the position grid to the next multiple of 16 with a deterministic zero input only at the writer. Each group of four positions has up to 32 coefficient signs. The 32 bytes of overhead give the family, purpose, architecture, rate, actual length, packet lengths and two checksums. The first header takes 28 bytes. The last four bytes of overhead travel only with the enhancement, so the first packet carries no checksum of future data. Up to $8(C-32)$ signs are available at full rate. No token IDs, source sentences, support addresses, precomputed keys or values go into a differential record.

Use two packets. Half the payload rounded down to whole bytes forms the first packet. Distribute the total number of signs as evenly as possible across all groups by floor differences. The flat model places the lower-indexed half of the signs in each group first. The multiscale model lays out groups in tiles of four. For each channel the four coefficient rows multiply an orthonormal Haar system on those four groups. Send the coarsest row first, then the half-interval contrast, then the two shortest contrasts. The full record contains the same number of bits for either choice. A prefix decoder treats missing coefficients as zeros and verifies the available packet. A full record must have both valid checksums.

Within each tile synthesize signs with either the identity or the transpose of the Haar transform, giving $\rho_j\in\mathbb R^{32}$. For position $i$ in group $j$ use $p_i=B_{i\bmod 4}\rho_j$ with fixed training-only matrices $B_r\in\mathbb R^{24\times32}$. This is a piecewise position-varying coefficient field in the ODE. No lookup operation maps a symbol to a stored word. It still costs bits proportional to length at a fixed rate. This construction is not a proof of sublinear storage. A size experiment must hold bytes fixed as the number of sentences grows.

## Dynamics

Let $S$ rotate channels on a 24-vector. Start $h_i=m_i=0$. Define $v_i=\tanh(h_i)$, or for the augmented system use $\dot m_i=2(h_i-m_i)$ and $v_i=\tanh(h_i+\tfrac12(h_i-m_i))$. Let $A_i(v)$ be the concatenated outputs of ordinary scaled dot-product self-attention, with queries, keys and values recomputed from $v$ at every derivative. Split the same 24 channels into one or four heads. Use a single 16-position neighborhood per tile or the whole population. The actual padded positions remain in the population in every model. Only unpadded positions count in the loss.

$$
\dot h_i=-0.7h_i+0.13(S-S^\top)h_i+b+
          Mv_i+O A_i(v)+p_i\odot(1+\tanh(Gv_i)).
$$

The varying coefficients contribute both drive and nonlinear gain. All weights except the transmitted signs and choices are shared across collections. Observe $h(1)$ as the main state, and $h(1/2)$ at an earlier depth for the same record. Use eight fixed RK4 steps to time one. Both observations are portions of the same trajectory, with no change of numerical step size. Also observe the complete time-one response to the first transmitted packet. This removes bits. It is different from stopping the full representation at half depth.

1. **State** toggles the coupled second state. Integrating its own equation gives $m_i(t)=2\int_0^t e^{-2(t-s)}h_i(s)\,ds$. This is memory of earlier depth at the same site. It cannot alone transport a message between sentences.
2. **Range** changes the attention graph from tiles to the entire document. Count all queries and keys in the participating graph.
3. **Modes** replace a single softmax normalization by four different content-dependent normalizations. The total projected width stays at 24.
4. **Scale** replaces the flat coefficient layout by the two-level Haar hierarchy. At a fixed packet size, the selection can trade broad detail for local variation.

Crossing these choices gives 16 designs. The four flags fit into a single byte. Equal bytes per record leave the size of the public library and live working state to be counted separately.

**Unique solution and asymmetry.** The maps through $\tanh$ take values in a compact cube. The finite softmax and all its input derivatives are bounded there for finite weights. Their compositions are globally Lipschitz in $h,m$. The remaining terms are linear or constant, so a unique solution exists on every finite interval for each finite record. Along $h_i=m_i=r\mathbf1$ as $r\to\infty$ the derivatives through $v_i$ vanish, leaving a nonzero skew channel term in the $h,h$ Jacobian block. Even with memory disabled that block rules out a globally conservative Euclidean field. The derivative of the last term with respect to the evolving state depends on the text's coefficients. These facts do not establish that the dynamics help. The reader might obtain nearly as much information from the drive alone.

## Matched direct competitor

Give a static neural map identical choices of graph, number of heads and multiscale coefficients. Train it independently with the same sign count and shared matrix shapes. Its input is $p$. Use a first direct attention residual and a second residual with optional access to the first input. Train the early readout and full readout by the same targets as the dynamic model. This control uses the same class of coefficients and content-conditioned choices, so a gain shared by both arms cannot be attributed solely to solving a differential equation.

A direct quantizer can be stronger on these texts. Keep explicit source-code competitors. The number of discrete outcomes per channel, all public prior sizes, times and early-exit errors matter. Larger public weights are a potential confound even at equal record length.
