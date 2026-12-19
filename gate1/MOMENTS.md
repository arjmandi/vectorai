# Can attention itself suggest better dynamics?

**Exploratory follow-up, after the first four test-novel outcomes.** A generic ring left a large gap to optimized static KV. The next comparison changes the equation to reflect the derivatives of the target function. It uses no text token bank at read time. It stays entirely at Gate 1.

## Exact structure and an approximation

Fix a head of dimension $d=32$, a public query $q$, a center $q_0$ rounded from the calibration mean, and $x=q-q_0$. Under the teacher, the probability of position $i$ along the path is proportional to $\exp(k_i^\top(q_0+s x)/\sqrt d)$. Write $a_i=k_i^\top x/\sqrt d$ and $Y(s)=\mathbb E_s[v]$. Differentiating a normalized exponential gives $p'_i=p_i(a_i-\mathbb E_s[a])$. Hence

$$Y'(s)=\operatorname{Cov}_s(v,a),\qquad
Y''(s)=\mathbb E_s[(v-Y(s))(a-\mathbb E_s[a])^2].$$

The first derivative is linear in $x$ at zero, and the second is a vector-valued quadratic form. The exact identities motivate the following **learned closure**. They do not prove it approximates the book. With $w=D x$ and zero initial conditions, use one coupled system over all 12 heads, 32 response channels $h$ and $r$ curvature channels $z$ per head.

$$
\begin{aligned}
\dot h &= W x + C[w\odot\tanh z] + 0.12(P-P^\top)h + 0.01(S-S^\top)h,\\
\dot z &= w\odot(1+\tanh(b)\odot\tanh z) +0.25 C^\top h
 -0.5 z+0.13(R-R^\top)z,\\
u(q)&=\mu+h(1)/8 .
\end{aligned}
$$

$P,R$ are cyclic shifts of the response and curvature channels respectively, and $S$ shifts heads. Every head has its own $W,D,C,b,\mu$. Data enter as response and curvature factors. There is no softmax over stored keys. Because $h'(0)=W x$ and $z'(0)=w$, the nonlinear part of $h''(0)$ is exactly $C[(D x)^{\odot 2}]$. The skew transport adds a smaller linear term. These slopes and curvatures can be learned jointly. Initialization uses the true response and covariance at $q_0$ computed at the writer.

At each fixed query the derivative of tanh is bounded by 1. The finite matrices and the fixed $w$ therefore give a globally Lipschitz vector field and a unique solution on the read interval. The partial Jacobian of the first line with respect to $h$ contains two fixed nonzero skew operators and no symmetric counterpart. The state evolution is not a potential flow. With nonzero fitted cross terms, changing the response changes the future curvature, and conversely.

## Test

Fit on the same 4,096 directions and select on the same 512 as in [the first comparison](FIT.md). Count the center, two response vectors or biases where applicable, the interaction matrices, bit widths, scales, checksums and all padding at **32,768 bytes** per book. Use the same fixed eight RK4 steps. Check endpoints with DOP853. Never fit a numerical solver. Include a same-weights deletion of the feedback from $h$ to $z$. The deletion is a diagnostic.

Refit two direct controls under the same cap. Use the same charged affine part, the same curvature factors, and a direct nonlinearity $w\odot\tanh(0.5w+b)$ or $w\odot\tanh(b+w)$, with the respective parameters learned. Strengthen the previous optimized KV challenger with a six-bit fit in addition to the prior four/eight-bit candidates. Keep the entire earlier static comparison, and show separate comparisons against the original ring, matching direct design and strongest rival. Optimize serialized errors. Any tuning uses calibration data or validation data only. The original novel test has already been seen. Its follow-up comparisons are descriptive.

Give the selected records a separate check on unseen directions from two other books. From each of *Alice's Adventures in Wonderland* and *The Wonderful Wizard of Oz*, take 64 randomly selected nonoverlapping blocks of 32 projected token queries each using PCG64 seeds 66201 and 66202. Evaluate those directions at ordinary strength and at 1.5 times their original vectors. No selection uses these responses. These directions were available to older work and are new to this inverse comparison. They are prose tokens with a different distribution from questions. Resample whole 32-row blocks within each title, preserving each direction's four outputs together. Use 10,000 paired draws. Report ordinary root relative squared error, error centered at the original calibration means and the six book-difference errors. Keep the original question sample unchanged.
