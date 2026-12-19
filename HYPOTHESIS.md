# Can an equation remember a book?

[Project](README.md) · [Testable definitions](PROBLEM.md) · [Applications](APPLICATIONS.md) · [Writer configurations](CONFIGURATIONS.md)

Imagine a book that says “Ada lent Ben the key” and later “Ben did **not** return it.” A reader should know who lent what to whom, retain the denial when asked for a short answer, connect both events when asked why, and produce the original words only when it can recover them. Changing *lent* to *borrowed* or deleting *not* is a small edit with a large effect. A representation can have small average embedding error and still fail this test.

**The hypothesis.** A text contains repeated relationships that a compact, coupled dynamical system can generate from a small amount of document-specific information. Given contextual embeddings, the intended use and a storage budget, a writer can discover such a system. If its dynamics carry useful structure, solving it should recover more of those relationships and their wording than the best static representation at the same cost. A separate hypothesis is that learned coarse-to-fine fields can make reading that system cheaper.

## 1. Encode the text by solving an inverse problem

A fixed encoder $E$ turns the text $T=(x_1,\ldots,x_N)$ into an ordered array $H=E(T)$. Each row describes a wordpiece or statement in context. A projection, if used, is specified in advance and its own losses are measured. In the example, the same word *key* can have different states depending on the sentence.

**Embeddings are the target. Attention is a way for positions to interact while the state evolves.** “Full attention” specifies which positions can influence each other at one derivative evaluation. The book can still be scored against its contextual embeddings. The most direct test reconstructs those states, then asks what facts and words survived. Earlier experiments that predicted answers to attention queries used a different target.

The writer receives $H$, an application $a$ and a byte ceiling $C$. It inspects the input for recurring patterns, changes, ambiguity and structure at different scales. It chooses the family and settings and emits a finite record $w=W(H,a,C)$. Every document-specific initial condition, boundary value, coefficient, forcing term, location map, model choice and readout parameter belongs in the bill. A shared prior can be reused across books if its size, training split and deployment cost are disclosed.

$$
\mathcal D_w[u]=0 \quad\text{on }\Omega,\qquad
\mathcal B_w[u]=g_w,\qquad \widehat H_i=R(u_w(s_i,1)).
$$

Here $s_i$ denotes position, $t$ in $u(s,t)$ denotes internal depth and $R$ reads out a state. The writer seeks parameters whose **unique forward solution** gives useful approximations at the observed positions. Many possible records may fit. The inverse can be expensive, and its cost matters even if reading is cheap.

### A concrete nonlocal equation

On positions $s\in[0,1]$ use an initial state $g_w(s)$ and recompute attention from the current states at every depth. One candidate is

$$
\begin{aligned}
L(s,r,t)&=\langle Q_wu(s,t),K_wu(r,t)\rangle/\sqrt d,\\
p(s,r,t)&=\frac{\exp L(s,r,t)}{\int_0^1\exp L(s,z,t)\,dz},\\
\partial_t u(s,t)&=-u(s,t)+\int_0^1 p(s,r,t)V_wu(r,t)\,dr,\\
u(s,0)&=g_w(s).
\end{aligned}
$$

The integral averages information from other positions with weights that themselves evolve. Weight from Ada to Ben can differ from weight in the reverse direction. The unit damping term is the explicit convention used in [the first nonlocal test](gate1/NONLOCAL.md), where the supplied formula ended at a minus sign. There are no spatial derivatives requiring additional boundary values in this example. On an equal grid the integral becomes row-normalized attention. Storing all pairwise weights is unnecessary. Computing dense interactions still costs quadratic work in the number of positions per evaluation at fixed width.

The [configurable family](gate1/machine/EQUATIONS.md) starts at zero and injects paid position-dependent coefficients into the drive and gain. Shared parameters implement the interactions. A nonzero skew channel term provides a concrete example of a nonconservative Euclidean field. A nonsymmetric Jacobian at one point rules out a smooth Euclidean gradient representation of that field in those coordinates. It says little about other coordinates, useful compression or the existence of a cheap shortcut.

### What can vary with the text?

| Design choice | What it could capture | What would expose a false gain |
|---|---|---|
| Additional state or memory | A latent thread that persists through depth | Give a direct model the same capacity and count peak memory |
| Nonlocal interactions | A later claim depending on a distant premise | Change only the premise, then compare local, global and frozen attention |
| Nonlinearities and multiple heads | Direction, negation, conditional relationships | Compare a direct nonlinear model with the same interaction and width |
| Position-dependent coefficients and scales | A recurring pattern and its rare exceptions | Give the same correction locations and bits to a linear model |
| Coordinates learned from repetition | Reused structures after reordering | Price assignments and repeat the comparison on rearranged and independent texts |

Some choices increase live work without increasing document bytes. The [mathematical diagnostics](gate1/LEVERS.md) separate these effects. The [implemented writer](CONFIGURATIONS.md) tests a subset of the choices. The selection rule and the advantage of dynamics are two distinct experimental questions.

## 2. Solve the chosen equation through fields

The original drawing shows a direction at each point and one curve following those directions. In Vectorai the arrows are numerical vectors describing how all latent states change together. An initial condition selects the trajectory. The term *field* includes general vector fields. Requiring a scalar potential would exclude some of the interactions under study.

A future learned solver would take the record, initial data, query location and tolerance. It would predict a coarse global evolution and corrections on successively finer regions. Composing those updates would approximate the requested solution. A neural operator, diffusion model or vision model is eligible if its output yields measurable numerical states. Nonlocal attention makes local refinement risky because an apparently distant position can change a local answer. An accuracy check must cover that dependency and charge any fallback.

Four different operations can look like zooming.

| Operation | What changes while reading |
|---|---|
| Refine a numerical solve | More steps, grid points or stricter tolerance for the same mathematical solution |
| Read to a later depth | A different state along the trajectory, for example $t=1$ after $t=1/2$ |
| Deliver another packet | More document-specific coefficients become available |
| Expand a semantic answer | More of the same answer and its supporting wording are requested |

Only the third operation brings additional stored information to the reader. A finer solve can reveal a distinction already encoded. The connection to a better summary or a faithful quotation requires separate evidence. [Gate 2 and Gate 3](PROBLEM.md) remain conditional.

## 3. Decode a solution into answers and evidence

A shared reader observes the reconstructed states. It may form new attention queries, infer typed facts or predict words. At read time it receives the record, public assets and the new request. The original source, token IDs, hidden states, raw key/value arrays, reference answers and private location tables are unavailable. A held-out grader can compare predictions with those references afterward.

For the key example, an answer naming Ben earns no evidence credit if the reconstructed transfer runs in the wrong direction. A plausible paraphrase earns no literal quotation credit. If the embedding already erases the difference between two source versions, a writer that sees only that embedding cannot recover the missing distinction reliably. The uncompressed reader is therefore an essential control.

## Current conclusion

[Local corrections](gate1/EXCEPTION-RESULTS.md) can rescue rare edits in repeated patterns. [Application-conditioned selection](gate1/machine/RESULTS.md) improves several preferences over one fixed equation. Matched direct controls explain much of that progress. **The decisive question remains whether the dynamics themselves buy more faithful information per byte.** [The first-round archive](archive/CONTRIBUTIONS.md) preserves the separate gains achieved by earlier retrieval and reading systems.
