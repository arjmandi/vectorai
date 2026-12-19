# Vectorai · Handoff for the next research session

**Start at Gate 1. Can the evolution of a compact equation recover a relationship that the strongest equally compact direct representation misses?** Show a small, interpretable result early. Then pursue the cause of each failure until there is evidence of a fix, a precise limit for that approach, or a concrete blocker. Keep negative outcomes visible. A convincing falsification of one design is progress.

The research checkpoint is [5635d3a](https://github.com/arjmandi/vectorai/commit/5635d3a82f9884e3e1d0cd82e4748966badc9842). Runs were paused. The next session should start with the diagnostic below. [Hypothesis](HYPOTHESIS.md) · [Problem and proofs](PROBLEM.md) · [Applications](APPLICATIONS.md) · [Configurations](CONFIGURATIONS.md)

**First ten minutes.** Check the checkout and available inputs. Show the prior result and the exact comparison you are about to make. Start with one previously seen development example. Report a numerical observation as soon as one is available. If preparation takes longer, show the specific missing prerequisite and which independent check can proceed. Keep new output separate from sealed results.

## 1. What changed in the hypothesis

**Encode.** A frozen encoder maps a text to ordered contextual embeddings $H=E(T)$. Each row describes a wordpiece or statement in context. A writer $W(H,a,C)$ inspects those embeddings, the intended application $a$ and the byte limit $C$. It emits one serialized record $w$ specifying a coupled differential equation, its initial or boundary data and any required choices. The inverse problem is to make the unique forward solution recover the useful structure of $H$ within budget. A unique forward solution gives no general guarantee that a compact inverse exists.

**Solve.** Embeddings are what we reconstruct. Attention is how positions influence one another. The image motivating this round ends after a minus sign. The [full-attention study](gate1/NONLOCAL.md) assumed unit damping and used the following equal-grid form.

$$
\dot u_i(t)=-u_i(t)+\sum_j
\frac{\exp(\langle Q u_i(t), K u_j(t)\rangle/\sqrt d)}
{\sum_k\exp(\langle Q u_i(t),K u_k(t)\rangle/\sqrt d)}
V u_j(t),\qquad u_i(0)=g_w(x_i).
$$

Here $x_i$ is position and $t$ is internal depth. Full attention means every position participates. Recompute queries, keys and values from the evolving states at every derivative evaluation. The [configurable family](gate1/machine/EQUATIONS.md) also uses paid, position-dependent coefficients and shared weights. The [factor prototype](gate1/FACTORS.md) uses a different, pooled nonlocal equation. Keep the results of these families separate. A general vector field allows asymmetric interactions. Nonlinearity alone cannot rule out a cheap shortcut.

**Decode.** A shared reader receives the record and a fresh question. It reconstructs states, then predicts roles, denials, relationships, source positions and wording. No original text, token IDs, private embedding or KV arrays, hidden passage access, answer cache or free assignment map. The grader checks predictions against the source after the read. Price every document-specific bit, including conditioning, scales, locations, headers and padding. Disclose shared assets, training, live memory and write costs. A smaller embedding error can still reverse a denial.

## 2. What the experiments actually settled

| Evidence at the pause | Implication |
|---|---|
| The [initial coupled study](gate1/REPORT.md) passed 0 of 7 required comparisons. The [full-attention study](gate1/NONLOCAL-RESULTS.md) passed 0 of the first 14 of 18. It changed 2,084 of 3,072 edited answer pairs and got both answers **with evidence** right on zero. | Attention did evolve. The important missing result is faithful recovery. Four whole-book comparisons remain open. |
| On [135 held story collections](gate1/machine/RESULTS.md), joint content and purpose selection beat the best fixed ODE for 7 of 10 weighted preferences and the strongest measured static rival for **0 of 10**. | The selector is useful within a family. Give direct methods the same selection opportunity. |
| The semantic zoom profile recovered 2,073 of 13,500 answers with evidence, up from 1,816 with a development-fixed ODE. A fixed direct design recovered 2,082. The full embeddings yielded 13,489. No 48-, 112- or 224-word suffix was exact. | There is considerable information loss before the answer. Suffix fidelity is a diagnostic. The external semantic zoom test is still open. |
| In the [2,048-byte exception test](gate1/EXCEPTION-RESULTS.md), local corrections raised success on changed pairs from 25 to **4,032 of 4,032**. A matched linear projection and a direct nonlinear reader also reached 4,032. Exact clauses were 78.69% for the ODE and 79.89% for linear. | The allocation of bits preserved rare changes. The equation has yet to earn credit for the gain. |
| With scenes shuffled, only **19.20%** of questions retained correct answers and evidence. With independent scenes, **2.80%** did. [Error analysis](gate1/INTERACTIONS.md) attributed 82.50% of final squared error to rounding on regular stories with 10% edits, 1.39% on shuffled scenes and 0.44% on independent scenes. | Regular material warrants a precision test. Shuffled material needs a better representation of recurrence and order. Independent material tests the rate limit. |

These are separate experiments. The earlier [retrieval and reading results](archive/CONTRIBUTIONS.md) used different information. Keep that work archived. Do not restart reranking, wrap scalar scores in solvable ODEs or train a field solver during Gate 1.

## 3. First result to show the user

**Recommended new diagnostic, still untested.** Take one development collection with recurring relationships. Show the same material in its original order, after a whole-scene shuffle and after a role or negation edit. Keep each version independent at write time. Keep a single 2,048-byte cap for each record. Report an actual before/after sentence, the recovered fact and the exact missing word or role if it fails. Include the strongest direct result beside the ODE result. A selected example illustrates the aggregate table and never replaces it.

### A cheap bound to check before fitting more models

The [pooled field](gate1/spectral.py) starts at zero. Each row has a document-specific drive $c_i$ and receives the same set of evolving offset means. If $c_i=c_j$, the two rows solve the same initial value problem with the same time-dependent inputs. Uniqueness forces $u_i(t)=u_j(t)$ at every depth. A shared, position-independent row decoder must give them the same prediction.

Group rows by identical decoded drive. For group $G$ let $n_{G,y}$ count occurrences of required label $y$. Even a perfect common prediction loses at least

$$
\sum_G \left(|G|-\max_y n_{G,y}\right)
$$

row labels, because at most the majority count in each group can be right. The corresponding squared state error is at least $\sum_G\sum_{i\in G}\|H_i-\bar H_G\|^2$ since the mean minimizes squared distance. Test exact equality after serialization. Near matches need a separate stability argument. These bounds concern row outputs of this pooled model. They do not bound an arbitrary question decoder with positional side information.

Report how many conflicting groups arise before and after rounding, with the forced error count beside observed errors. If the bound is large, add a **paid** feature that separates the conflicting groups. If it is small, examine omitted structure and quantization. A zero lower bound proves nothing about success.

## 4. How to explore obstacles, in order

1. **Scientific.** Identify the lost distinction. Check uncompressed teacher and decoder performance, the projection ceiling, collisions, order cost and rounding separately. Use the [projection identity and derivative test](gate1/LEVERS.md) to predict which interactions can recover missing structure. Across 288 earlier configurations none beat the ideal unrounded projection in its own basis. That reference diagnoses geometry. A separate finite-byte control decides competition.
2. **Architectural.** For shuffled material, discover recurring roles, objects, locations and wording from embeddings. Encode membership and order. Try interactions between factors, with a direct product term as a control. For regular material, move bits toward low-margin facts and wording at fixed total bytes. For independent material, vary length at a fixed cap and measure the first quality failure. Revisit latent memory, range, nonlinear heads and multiscale coefficients only with a predicted failure they can address. [Ten use-specific directions](gate1/LEVERS.md#ten-ways-of-specifying-what-should-survive)
3. **Engineering.** Implement the smallest decisive comparison. Restore from serialized bytes in isolation. Record total bytes by component, fit time, read time, peak memory, actual errors and one concrete failure. Verify numerical accuracy before optimizing kernels. Refit competitors independently with the same information and opportunity to select.

**Repeat when blocked.** Write down the failed prediction, two plausible causes and the cheapest experiment that distinguishes them. State the outcome that would reject each cause. If a static control ties, retain the useful encoding result and move to a new mechanism for dynamics. If a limit is proved, state its assumptions and change the assumption being tested. Keep prior outcomes and denominators intact. Do not optimize against the held set or continue until a lucky interval turns positive.

### Code already available

- [Factor design](gate1/FACTORS.md), [record and reader](gate1/factor_code.py), [candidate layouts and ranking](gate1/factor_fit.py), [tests](gate1/tests/test_factors.py). The prototype has serialization, feature discovery and scoring of modes. It still needs an integrated writer, isolated evaluation and fresh held results. The fixed nine-statement block is a controlled grammar assumption.
- Adapt the [local coefficient fit](gate1/innovation.py) to the factor basis. Project and expand with `Grid.analyze` and `Grid.expand`. The original `spectral.inverse` uses Fourier coordinates. Reusing its indices unchanged would test the wrong basis. A factor record costs 32 header bytes, membership bytes and $4+3b$ bytes per selected 24-channel mode at $b$ bits, before padding.
- Compare the old positional basis, the new basis with independently fitted linear, direct nonlinear and ODE readers, a grammar-aware compression control and strong quantization. Allow each the same metadata and byte limit. Use a matched selection rule. Grade original, edited, paraphrased, reordered and independent sets separately. Demonstrate transfer beyond the controlled grammar before drawing conclusions about books.
- [Pending book study](gate1/FRAME.md) is separate. At the pause *Alice* had partial scoring with the reference audit unfinished. *Oz* had direct and evolving fits saved. Its scheduled fit was interrupted and the frozen fit remained outstanding. Check caches and available disk before resuming. Local `gate1/tmp/` is ignored by Git. A new clone needs the [replay prerequisites](gate1/REPLAY.md). With verified local inputs, run the following from `gate1/` in the research environment. Keep the original [18-comparison contract](gate1/NONLOCAL-SCORE.md).

```sh
python particles_fit.py --panels words --only whole-oz --kinds scheduled frozen
python frame_score.py --books alice --audit
python frame_score.py --books oz --audit
python frame_score.py --report
```

## 5. Standards for a claim

**Gate 1** needs lower reconstruction error and better verified semantics, including roles, negation, composition and counterfactual edits, at matched storage against the strongest eligible alternatives. Freeze splits, rates and primary outcomes before grading. Use at least 2,000 paired resamples, normally 10,000, grouped by source. Recompute the strongest observed rival in each draw. Report paired 95% limits and simultaneous checks. Keep difficult and impossible cases. Label follow-ups on seen data exploratory.

For a **state-of-the-art** comparison, search current primary papers and official implementations for the precise task. Record version, dataset, representation target, external memory access, total size, training conditions and hardware. Reproduce competitive methods under matched conditions. Include direct neural codecs, low-rank models and quantization. Compare KV methods on a shared attention-response task. When only local controls are comparable, limit the claim to them. [Starting references](gate1/machine/RELATED.md)

**Gate 2** opens only after Gate 1. Hold the record and endpoint fixed. Check cheap analytical or few-step alternatives and show whether numerical refinement improves meaningful outputs. **Gate 3** then tests a neural operator, diffusion model or vision model predicting coarse global flow and local numerical corrections against RK4, adaptive RK45 and applicable spatial solvers. Charge all refinement and validation. Solver resolution, depth, packet size and displayed detail are four independent controls.

The [ten configurations](CONFIGURATIONS.md) remain available. The [application goals](APPLICATIONS.md) retain their priority.

1. **Semantic zoom.** Same record and question, nested 48 → 112 → 224 words, exact spans, no lost negation and positive paired margins at each level and on average.
2. **Cheaper repeated inference.** At least 2× lower total wall time on 10,000 fresh requests per collection against the cheapest qualifying direct policy. Include writing, retrieval, field construction, reading, verification and formatting. Report no loss and one-point tolerance on answer F1 and located source accuracy.
3. **Adaptive computation.** Beat the best fixed depth or query-independent mixture at equal mean work, halve expensive reads at the quality floor, protect hard cases and report real service time.

Also retain long-range reasoning, long-context memory compression, traceable generation, progressive transmission, semantic version comparison, persistent AI memory and large-scale knowledge synthesis. Each has a separate external test.

## 6. Keep results visible

Show the first diagnostic before launching a long sweep. During active work, give short updates about once a minute when something changes. At each completed comparison report **what changed, sample count, bytes, ODE score, strongest direct score, uncertainty, one failure and the next decision**. During a long run give the completed count and remaining work. Label partial results clearly. Keep a running Markdown table with links to the raw outputs so a new session can recover the evidence even after interruption.

| Test and evidence | Population and bytes | Coupled | Strongest direct | Paired difference | Decision |
|---|---|---|---|---|---|
| [Previous result on 10% edits](gate1/EXCEPTION-RESULTS.md) | 16 collections, 2,048 B each | 4,032 / 4,032 changed pairs | 4,032 / 4,032 | 0 points, saturated sample | Test where order ceases to reveal the underlying relationships |
| Proposed comparison on shuffled scenes | Development first, 2,048 B each | Pending | Pending | Pending | Measure conflicting drives and the bytes needed to separate them |
