# Can an encoder design a different equation for each text and purpose?

**Gate 1 · Proposal and evaluation contract · 19 December 2026 UTC**

**The useful object is a writer that takes a contextual trajectory, a purpose and a budget.** For example, a writer preparing a novel for exact quotation should spend information on precise wording, including negatives and who did what. A writer preparing the same novel for a cheap first answer should spend some of those bits on a short, trustworthy first view. If the two records are different, their separate storage and writing costs both count.

The original fixed-equation [nonlocal experiment](NONLOCAL-TEST.md) was underway when this question was raised. Preserve those results. Add a **selection experiment**. The hypothesis includes two separate possibilities. Conditioning a writer on use could help, and using a differential equation as its output could help. They require separate controls.

## Equivalent for what?

Let $H=E(T)$ be the text's contextual embeddings. Let $a$ be a use supplied by the caller and $C$ a per-text byte cap. For each use define a family of permitted questions $q$, a distribution $\nu_a$, a reference observation $O_a(H,q)$, a decoder $D_a$ and a loss $\ell_a$. A record $w$ specifies a model family, coefficients, initial conditions and any required variable metadata. Its solution is $u_w$. Define

$$
d_a(H,w)=\mathbb E_{q\sim\nu_a}
\ell_a\big(O_a(H,q),D_a(u_w,q)\big).
$$

A record is **equivalent at tolerance $\epsilon$ for use $a$** when $d_a\le\epsilon$ and the named safety constraints such as preserving explicit denials hold. If a promise covers every request, take a supremum instead of an average. The more restricted the queries and the more tolerant the observation, the more distinct books a code might legitimately map to the same record. Exact agreement on all coordinates of $H$, recovery of original words, agreement with a teacher on selected requests, and factual correctness relative to the text are different statements. Measure teacher error against the source separately. Two texts with the same $H$ and different required outputs cannot both be recovered by any deterministic writer receiving only $H$.

**Why a purpose can save bits.** Suppose a family contains $2^b$ independently selectable fact sequences and $2^c$ independently selectable paraphrase patterns, all distinguishable in the embeddings. Every fact-only reader must distinguish at least $2^b$ cases. A reader recovering both must distinguish $2^{b+c}$. These require at least $b$ and $b+c$ bits respectively. A shared enumeration achieves the limits for this finite example. If a fact negation counts as a paraphrase, the partition is wrong. If a stored record must serve both purposes simultaneously, the larger bound applies. Nothing in this argument gives a differential equation an advantage over a static representation.

## The machine

1. **Inspect the embeddings.** Estimate variation across positions, operator rank, local predictability, variation at multiple window sizes and confidence of public, training-only attribute decoders. Use only the trajectory and allowed metadata. No evaluation questions, support indices, true token IDs or held answers enter the writer.
2. **Choose a family and allocate the rate before fitting.** A public rule fitted on development texts estimates the quality and resource costs of each admissible equation for the requested purpose. Choose the most promising feasible design. Reserve space for the choice, scales, any local adjustments and precision metadata. A model generating coefficients directly and a search refining a quantized proposal are both possible writers. A search that sees all candidate outcomes is a separate upper comparison, never counted as a single cheap dispatch.
3. **Fit and serialize.** Use a text-derived loss $\widehat d_a$ available to the writer. For a chosen architecture $j$, fit $w$ to minimize $\widehat d_a+\lambda_a C_\mathrm{read}+\eta_a C_\mathrm{write}$ subject to the byte cap. Unknown costs and quality require estimation. The writer may decide that the cap is inadequate. A missed answer stays in the denominator. The stored record contains everything text-dependent needed by the reader. A shared trained writer, trained readers and any dictionaries have separately reported costs. A collection-specific fine-tune belongs in $w$.
4. **Read in isolation.** Recreate the state using the selected equation, then decode permitted observations. Distinguish the effort of fitting an equation from the effort of solving it and reading an answer. Preserve a full numerical reference when discrete predictions are sensitive to small state differences.

If the choice among $J$ families can affect output, it is information. A fixed-length choice costs $\lceil\log_2 J\rceil$ bits per independent choice unless determined by other paid fields or truly common external input. If many sections need different families, the selector can consume most of the budget.

## Four design choices

| Choice | Controlled intervention | Cost to track |
|---|---|---|
| Extra coupled state | Add a second state with tied connections and return coupling to visible content | Additional evolving coordinates, any new learned coefficients |
| Nonlocal memory | Expand the attention neighborhood while holding projection shapes fixed | Participating pairs, working memory, elapsed time |
| Multiple nonlinear modes | Split the same projected channels into heads with separate normalizations | Heads, projection sizes, nonlinear evaluations |
| Position-dependent structure | Allocate coefficients across coarse and local basis functions at a fixed total rate | All local coefficients, boundaries and selection bits |

Tied coefficients permit more state variables without more per-text storage. Extra states can have a real computational cost. Uniqueness precludes crossing of complete trajectories at the same time under the same well-posed flow. Visible projections can coincide. A local derivative can use many neighbors and can propagate information farther over time. The attention test measures the advantage of immediate long-range interaction. All four choices are empirical. The [positional spectrum](POSITION.md) gives a concrete reason to retain local variation.

## Uses and safeguards

* **Reconstruction** prioritizes all embedding coordinates. Measure root relative squared error and exact token or clause recovery, with the full-state decoder ceiling.
* **Semantic zoom** prioritizes the short answer, polarity, argument binding, support and exact expanding context. A training loss on these attributes is only a proxy. Validate the output separately. The original 48, 112 and 224-word tests on novels require exact word spans and stable answers. A controlled clause test cannot satisfy them.
* **Adaptive computation** prioritizes information sufficient for a reliable early exit plus the ability to refine uncertain cases. Test the early observation against a full read with the same record. A confidence score without calibrated error and counted work is insufficient. Varying the available representation is distinct from varying the numerical integration accuracy.
* **Repeated inference** changes the price placed on writing versus reading. For $R$ fresh requests use $C_\mathrm{write}+R\,\mathbb E C_\mathrm{read}$ at matched quality, including profiling and verification. The original 10,000-request service criterion remains separate. No runtime claim follows from a reduction in bytes or states.

The writer needs the use from its caller. The embeddings alone do not identify whether the next reader wants a quotation or a plot outline. If future uses are unknown, report the cost of a combined record and test it against separate records. A goal-specific summary cannot promise to recover every discarded distinction later.

## How to tell what worked

Compare each of (i) one fixed equation, (ii) an equation selected only by use, (iii) an equation selected only by content, (iv) a writer conditioned on both, (v) the same selection opportunity for static models and (vi) a hindsight upper comparison. Keep the candidate pools, bytes and observations aligned. Evaluate on new texts, use whole-text paired resamples, and show both successful and harmful selections. Saving bits through prediction or better allocation is a valuable encoder result. Giving the dynamics credit requires a separate win against the strongest equally conditioned static writer.

Finally measure **how many sentences survive** as the allowed bytes rise. For each rate report the number of reconstructed facts, the fraction of answers supported by exact reconstructed facts and the largest tested length satisfying predeclared fidelity floors. Keep the layout, vocabulary, priors and use fixed in each comparison. Compare ordered texts with disrupted order and with controlled recurring and independent sources. A repeated template can be described with a few coefficients. A static periodic code can also exploit that. A larger state or more complex equation creates no extra observations of the book.
