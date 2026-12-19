# Problem definitions and decision rules

[Hypothesis](HYPOTHESIS.md) · [Applications and external tests](APPLICATIONS.md) · [Configurations](CONFIGURATIONS.md)

The scientific question is whether interacting dynamics preserve more useful structure for a given cost. The product question is whether this leads to better answers, cheaper service or safer decisions about when to stop. A good answer to one question leaves the other open. This page consolidates the work at the pause. The original protocols govern the results already reported.

## Information and equivalence

Fix a text $T$, encoder $E$, target $H=E(T)$, application $a$, allowed family of queries $q\sim\nu_a$, byte ceiling $C$ and public assets $P$. The writer sees $(H,a,C)$ and emits a finite record $w$. The reader obtains $P,w,q$ and solves for $u_w$. Let $O_a(T,q)$ be the source truth, and let $D_a(P,u_w,q)$ be the prediction. For a representation test, substitute the specified observation of $H$ for the source truth and also grade against the source wherever possible.

$$
d_a(T,w)=\mathbb E_{q\sim\nu_a}\!
\left[\ell_a\left(O_a(T,q),D_a(P,u_w,q)\right)\right].
$$

A record is equivalent **for that use** at tolerance $\epsilon_a$ if $d_a\le\epsilon_a$ and every declared hard constraint holds. An all-queries guarantee uses a supremum. An average cannot certify that every denial survived. Exact recovery of the original text, recovery of a projected embedding and agreement on a set of questions are distinct promises. [Formal contract](gate1/MACHINE.md)

The ideal writer minimizes the expected loss under a storage constraint and any declared latency, memory and reliability limits. A deployable writer estimates likely distortion from permitted inputs before seeing held questions. A selector with hindsight is a diagnostic upper bound. Only the deployed selection procedure receives credit.

### What constrains compression?

* **Input ceiling.** Suppose $E(T_1)=E(T_2)$ but the required answer to the same question differs. A deterministic writer and reader see the same inputs and give the same answer for both. At least one fails. Measure this ceiling with the original embeddings before blaming the equation.
* **Rate ceiling.** With fixed public assets, a fixed $B$-bit record distinguishes at most $2^B$ cases. If $M$ texts demand mutually incompatible outputs at the chosen tolerance, covering them all needs at least $\lceil\log_2 M\rceil$ bits by counting. Charge length and framing for variable records. More numerical precision cannot distinguish two texts with the same record.
* **Scale claim.** Compare curves of quality versus actual bytes over growing text lengths, both at a fixed absolute cap and a fixed rate. A record using two percent of each text still grows linearly with length. Report the longest input meeting the declared constraints and the break-even point after shared costs. No universal text size follows from one favorable corpus.

For $n$ stored collections, total deployed size is the union of required shared assets plus the sum of unique record bytes and any directory or routing data. Include a writer if it is deployed. Different application records for one book all count. Report encoder size, temporary storage, peak live memory, fitting time and read time separately. For example, [the controlled semantic zoom panel](gate1/machine/RESULTS.md) used 31,441 record bytes for 1,569,158 source bytes. Adding 2,244,497 public bytes gave 2,275,938 bytes before executable code and the upstream encoder. This panel did not break even.

## Gate 1 · Does the equation store useful structure?

**Status: open.** Write one genuinely coupled system with a well-defined solution. Serialize it, discard the source-side state and restore in an isolated reader. No source-specific hidden vectors, token identities, KV arrays, raw passages, answer cache or uncharged position maps may cross that boundary. Diagnostic tools and graders may use references after prediction. Check that removing cross-position dependence changes the reconstruction and that the capability survives rounding.

| Test | Evidence needed |
|---|---|
| State reconstruction | Report errors on the declared target and centered variation. Include the uncompressed teacher, projection loss and an inexpensive mean predictor. Report all declared rates. |
| Semantics | Separate role binding, polarity and composition. Count all required support facts and locations. On paired edits require the correct outcome for both versions, including changed answers. |
| Wording | Measure literal matches, omissions, substitutions and source positions separately from semantic scores. Record abstentions. |
| Equal-cost alternatives | Compare low rank or SVD, clustering, vector and scalar quantization, and matched linear and nonlinear direct decoders with the same available features and selection privileges. Use KV compression on a common attention-response task. Compare embedding representations on a common state and answer task. |
| Attribution | Refit alternatives with the capacity freed by disabling evolution, coupling or memory. Give static controls the same spatial basis, correction locations, quantization budget and application selection. Separate the contribution of the shared prior. |

A positive result requires lower reconstruction error and higher semantic accuracy than the strongest eligible static competitor on the prespecified primary comparisons, with paired 95% limits in the favorable direction and simultaneous checks. Report failed comparisons in full. An exploratory preference score, one favorable rate or a more expensive baseline cannot substitute for these tests. The [first protocol](gate1/GATE.md), [nonlocal comparison](gate1/NONLOCAL-SCORE.md) and [selection study](gate1/machine/STUDY.md) use distinct panels and criteria.

### What is already proved?

1. **Forward solvability.** For the [nonlocal system](gate1/NONLOCAL.md), bounded initial data and finite matrices give local Lipschitz control and a finite-time growth bound. In the [configurable system](gate1/machine/EQUATIONS.md), bounded activations and finite attention make the nonlinear part globally Lipschitz on the finite grid. A fixed record determines a unique solution.
2. **Restricted inverse.** For [one specific damped family](gate1/INVERSE.md), let $F(c)$ be its endpoint and $B$ a fixed orthonormal spatial basis. The equation $B^\top F(B\Theta)=B^\top H$ has a unique real solution by a contraction with factor below 0.75. This matches the projected target. Error outside the basis, finite precision and solver error remain. The guarantee does not extend automatically to other families.
3. **Attribution.** Let $\Pi=BB^\top$, $E_\perp=(I-\Pi)H$, $W=(I-\Pi)Z$ and $J=\Pi(Z-H)$ for any restored output $Z$. Orthogonality gives

$$
\|H-\Pi H\|_F^2-\|H-Z\|_F^2
=2\langle E_\perp,W\rangle_F-\|W\|_F^2-\|J\|_F^2.
$$

Indeed $H-Z=(E_\perp-W)-J$ is an orthogonal decomposition. To beat exact linear projection the additional structure has to align with what was missing strongly enough to pay for its magnitude and any damage to the retained part. A direct nonlinear reader can also satisfy this identity. [Derivation](gate1/LEVERS.md) · [Measured interactions and rounding](gate1/INTERACTIONS.md)

## Gate 2 · Is an accurate numerical solve useful?

**Conditional on Gate 1.** Hold the record and mathematical endpoint fixed. Obtain a high-accuracy reference with independent checks. Vary step count, tolerance and spatial discretization separately. Compare against simplifications, exact special cases, frozen weights, one or a few updates and a fitted direct approximation at comparable cost. Measure state error, changes in verified answers, rare reversals, time and memory.

Require a material gain from resolving the dynamics and a documented gap over the tested shortcuts. A nonlinear interaction or asymmetric Jacobian alone cannot prove there is no closed form. Report precisely the shortcuts tested. If a cheap approximation already recovers all useful distinctions, stop the solver claim for that family. The [existing numerical audits](gate1/machine/RESULTS.md) check the reliability of Gate 1 measurements.

## Gate 3 · Can a learned field solver improve the trade-off?

**Conditional on Gates 1 and 2.** Freeze eligible records. Train on separate equations and evaluate on unseen ones. Predict numerical coarse trajectories and local corrections. Test global-only, local-only and combined refinement. Include perturbations outside the requested region. Compare fixed RK4, adaptive RK45 and applicable spatial or multigrid methods, plus the cheapest qualifying shortcut. Use the same hardware, precision policy and request distribution.

Measure error against the reference solution and verified task outputs. At equal error require lower end-to-end latency, or at equal latency require lower error, with uncertainty. Include field construction, all refinements, validation and fallback. Report tail latency, memory, public solver size, training amortization and failures. Recheck the [application contract](APPLICATIONS.md) separately even if the solver wins.

## Evidence standard

Keep collections, articles or books intact in splits and paired resampling. Use at least 2,000 draws, ordinarily 10,000. Recompute the strongest observed comparison in each draw. Freeze learned choices before grading. Report simultaneous checks for families of claims, denominator, missing cases, reference availability and transfer. Keep unsupported, impossible and difficult examples in the primary population. Mark follow-ups on familiar data as exploratory. A local comparison supports a local conclusion. A broader state-of-the-art claim needs an independently matched public evaluation. [Original acceptance rules](archive/zoom/GOALS-UPDATE.md)
