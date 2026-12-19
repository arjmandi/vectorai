# Does evolving attention add information at a fixed record size?

**Exploratory comparison.** The suggested equation arrived after the first book and story studies. We already know the older systems' outcomes on the development texts. Preserve those outcomes. Estimate the incremental effect of **attention recomputed from evolving content** while keeping the hypothesis at representation. Compare on the same natural books and controlled texts, then test the selected designs on fresh material before claiming transfer.

## Where the book is stored

Start with the exact [nonlocal equation](NONLOCAL.md). Let $u=(c,z)$, where $c\in\mathbb R^a$ carries content and $z\in\mathbb R^p$ carries public positional features. Start all content at zero, $z_i(0)=\phi(x_i)$, a deterministic bank of sines and cosines including the fundamental, as in the original [format](record.py). This function exists at every real position. No index identifies a word or a key in a table. Fit $Q,K$ and $V$ for each text. Give $V$ the block form

$$ V=\begin{bmatrix}V_c&V_z\\0&0\end{bmatrix}. $$

Thus the whole content channel of the solution is created by the nonlocal attention term. Every site is in the normalization at every reader stage. Include the site itself. No additional feed-forward layer, per-word latent code, memory bank, layer normalization, causal mask or implicit residual passage is available to this model. Verify that $V_z$ is nonzero on the rounded record. In this experiment a book's information can enter **only through its dynamic matrices**, dimensions and lengths. The zero positional rows of $V$ are a property of the specified architecture. The reader evolves the whole state, including positional damping.

## Four refits

Use a rank-$d$ query/key pair in all models. Use the same initial conditions, position rule, fixed eight classical RK4 steps for the ODE models, objective, byte cap and quantization. Let $X$ denote the initial Fourier coordinates, and write $A$ for row-normalized exponential attention.

| Model | Attention | Value update |
|---|---|---|
| Evolving | $A(c(t),z(t))$ | $A(c,z)(cV_c^\top+zV_z^\top)-c$ |
| Scheduled | $A(0,z(t))$ | $A(0,z)(cV_c^\top+zV_z^\top)-c$ |
| Frozen | $A(0,X)$ | $A(0,X)(cV_c^\top+zV_z^\top)-c$ |
| Direct | $A(0,X)$ | $A(0,X)XV_z^\top$ in one pass |

All three ODEs have $\dot z=-z$. Scheduled attention permits the changing sharpness that comes solely from positional damping. It excludes any influence of evolving **content** on the weights. Frozen attention also removes this time dependence. Allow each control to spend freed matrix columns on additional position features. These are fresh fits. Also measure interventions on the evolving record without changing coefficients, in which the content feedback to the weights is suppressed, the original attention is held fixed, the population is replaced by an identity or uniform attention matrix, or position order is permuted. Only the original reader is the candidate.

For a second no-interaction comparison, include the original direct sine and tanh networks and all feasible static quantizers. Include the stronger learned and semantic source-code competitors on the same statement task. No competitor receives the raw tokens for scoring an answer. Static methods can store fully priced indices of quantized hidden vectors. The equation cannot.

## Interfaces

* **Controlled semantics.** Fit all 2,000–5,290 contextual statement projections in each [bAbI collection](GATE.md) at the same 2% caps of 3,073, 1,169 and 2,613 bytes. Use $a=24,d=8$, the earlier public projection, attribute reader and interpreter. Never fit a record on answers or support annotations. Score answers, exact reconstructed facts and answer-plus-evidence on all three tasks. Test the order-changing [matched pairs](PAIRS.md) separately, with the same 2,722-byte cap per text.
* **Wordpiece trajectory.** Use all 36,219 and 48,546 wordpiece positions in the two [natural books](WORDS.md). Use $a=64,d=16$. Learn a common orthonormal 64-channel basis of final hidden vectors from *Wild* and *Looking-Glass* only. Fix a single scalar normalization. Return to the original 384 channels by the corresponding affine lift. Report the irreducible orthogonal residual and measure reconstruction in **all 384 channels**, both uncentered and centered at the book mean. Projected error and wordpiece readout from a training-only head are secondary. Use the same 8% source caps of 11,802 and 16,605 bytes. No book-specific public parameters.
* **Accounting.** A 32-byte header contains architecture, bit width, ranks, site count, lengths, checksum and reserved fields. Each matrix row costs its packed symmetric codes plus one 16-bit scale. Charge unused padding. For $r=d$ the number of stored coefficients before scales is $(a+2r)(p+a)$ for evolving, $(a+2r)p+a^2$ for scheduled and frozen, and $(a+2r)p$ for direct. Maximize even $p$ under the same cap. Publish shared assets separately. Do not compare a projected error to a full-state error.

The writer may approximate full sums with subsets of actual global coordinates for optimization on long texts. The reader must always use the declared complete population. Training trials and selection use only continuous target states. Specify fitting details after a training-only pilot and before scoring new records. Audit the reader against an independent implementation and report any numerical sensitivity. Do not tune a solver.

## Evidence required

First ask whether evolving attention beats the separately fitted scheduled, frozen and direct models on state error. Next ask whether it beats the strongest independently priced static models on reconstruction and downstream meaning. A gain in the first comparison is interesting even if the second fails, and insufficient for Gate 1 on its own. Preserve the original seven outcomes. Use 10,000 paired resamples by story, scene pair or chapter, retaining entire groups and reselecting the strongest rival inside each draw. Include simultaneous limits for the new principal comparisons. Conditional intervals do not account for optimizing against these development books. Do not interpret sensitivity to interventions, or a changing attention matrix, as proof of compression.
