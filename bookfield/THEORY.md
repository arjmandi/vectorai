# A book as a queryable differential equation

**The unit of information in this proposal is a distinction a reader may need to make.** Two editions can use different words for the same event. One inserted “not” can reverse that event. A memory adequate for one question can fail another.

The simplest worked example uses two small records. In the first story, Noor sends a key to Jon. In the second, Jon sends a key to Noor. They have the same unordered words. A model that retains only word counts must give both the same answer to “Who received the key?” A model that stores the ordered relation (sender, action, object, recipient) can answer by selecting the recipient. Neither a larger drawing nor a more accurate integrator can restore the missing role. This is the basic test a proposed field has to pass.

## 1. State the task before selecting the equation

Let B be the ordered token sequence of the defined edition and tokenizer. Let Q be a distribution of requests. A request can seek evidence, a fact, a chronological overview, a particular position, an exact sequence, or the response of one attention head. For a request q and a detail setting j, let T(B,q,j) specify the desired answer and D measure the loss. Two books are equivalent for this purpose if their targets agree for every allowed q and j. Allow a tolerance by bounding expected or worst-case loss. Pairwise closeness at a tolerance need not itself be transitive.

A writer W reads the book once and stores finite coefficients C = W(B). A new query can use a shared encoder. An independent model G produces a numerical field for a specified equation family. A solver S returns a state. A readout R turns it into a distribution, an extract or words.

```text
book B  →  encoder W  →  coefficients C, scale assignments and any value codes
request q + C  →  equation E  →  field G  →  solution S  →  readout R
```

All book-dependent information must travel in C. Report the shared networks separately, including any trained on that book. Replaying a full teacher's key and value arrays is an identity check. A candidate replacement must actually survive removal of those arrays. A compressed array used to parameterize the replacement still costs space. The isolated reader in [experiments/isolation.py](experiments/isolation.py) starts in a fresh directory, copies just the declared assets and runs in a separate Python process. The evaluator alone sees the reference. The 36 pregenerated query vectors per novel are an offline convenience. A new string requires the shared MiniLM encoder.

A useful design minimizes expected D subject to storage, response time, peak memory and a false-answer budget. Alternatively minimize total cost at a fixed quality floor. Score several targets independently.

| Request | What must survive | Measurement here |
|---|---|---|
| Head response | The query-dependent weighted value | Relative Euclidean error over a set of queries |
| Evidence | Address of a passage supporting the answer | At least one marked passage in the top three |
| Answer | The relation asked about | Controlled role tests and exploratory short-answer overlap |
| Overview | Salient events, sequence and scope | Distinct marked event windows touched, output length and excerpts |
| Quotation | Ordered identities | Position accuracy, perfect passages, entire normalized sequence |

The overview measure is a proxy for access to supporting text. It cannot certify coherence, entailment or even that an answer model used the indicated evidence. A correct answer from a model that already knew a famous novel is weak evidence of memory. Reader quality is the target. Storage is one of its costs.

### Limits on “more information”

Fix shared model weights and all other side information H. With query and scale fixed, the read follows B → C → field → solution → answer. Random seeds are independent of B conditional on C and H. If two possible books have the same C, every later operation has the same output distribution for both. With opposite binary answers and equal priors, at most one half of such cases can be correct on average. Equivalently, conditional data processing gives I(B; answer | q,H) ≤ I(B; C | q,H). A model can add an implication, translate, combine facts or recall a fact from H. It cannot establish which of two indistinguishable histories occurred.

If M possible books require different exact answers, a fixed length code needs at least ceil(log2 M) bits by counting. If all length-N sequences over a vocabulary of size V are admissible and all positions can be requested, M = V^N. This is a worst-case bound. Structured books can have shorter descriptions. An arbitrary-precision real coefficient can merely conceal the cost in its digits.

## 2. One scalar function for attention

For one fixed attention head, let X contain the contextual states that enter it, including any position information. Q, K, V are the corresponding learned affine projections. A query vector q can be a row of Q or an externally supplied vector in the same space. For the positions i allowed by the mask, write

$$
s_i(q) = q^T k_i / \sqrt d + \log \pi_i, \qquad
A_i(q) = \frac{\exp s_i(q)}{\sum_j \exp s_j(q)} .
$$

Positive priors can represent multiplicity or a positional preference. Exclude forbidden positions from the sum. At least one position must be allowed. The [Transformer](https://arxiv.org/abs/1706.03762) uses scaled dot-product attention. A query describes what to compare, keys specify how to find something, and values determine what is returned. The output of this head is a weighted mixture. Residual connections, normalization, other layers and the language decoder are further operations.

Introduce a value probe r and optional position marks a. Define

$$
\Phi_B(q,r,a)=\log\sum_i\exp\{s_i(q)+r^Tv_i+a_i\}.
$$

Differentiating a log of a sum of exponentials gives each term's normalized exponential. At r = 0 and a = 0,

$$
\partial_{a_i}\Phi_B=A_i(q),\qquad
\nabla_r\Phi_B=\sum_i A_i(q)v_i,\qquad
\nabla_q\Phi_B=\sum_i A_i(q)k_i/\sqrt d .
$$

This is an exact scalar potential on the extended variables, including when K and V differ. A single function for multiple heads can sum their potentials with distinct probe coordinates. Querying the original self-attention rows also requires the corresponding q values, token positions, layer, masks and conventions. A new natural-language question still needs a compatible query encoder. The equation is a description, and its parameter count may equal the original arrays.

**Why introduce r?** Even with equal dimensions, the Jacobian of the attention output as a function of q is the cross-covariance of values and keys divided by √d. It need not be symmetric. For example take two positions, k₁ = v₁ = (0,0), k₂ = (1,0) and v₂ = (0,1). The second component of the output varies with the first query coordinate, while the first component is identically zero. This precludes an ordinary potential in q alone. [Modern Hopfield networks](https://arxiv.org/abs/2008.02217) give related tied-pattern energy dynamics.

**What cannot be inverted?** For fixed Q and K one may change V without changing A. Adding a constant to all row logits changes no weights. A simultaneous permutation of unmarked keys and values preserves the entire external query response. Changing the basis Q → QM and K → K(M inverse)ᵀ with M invertible leaves QKᵀ unchanged. These are ambiguities of the mathematical map. A particular trained encoder can leak word identity empirically. None of these examples proves that all representations of natural language are equally lossy.

**How to make an ordered book identifiable.** One explicit construction supplies a position query or a unique address per i, and value features containing a token identity. For example give the requested position an extra logit L and all others zero. If L > log(N−1), the requested position carries more than half the attention. When the values are one-hot token indicators its word wins even if every other token is the same distractor. The identity indicators and addressing convention supply the information. Storing only unmarked mean values loses this property. In the pilot we test cheaper or noisier alternatives to these indicators.

## 3. Two ways to compute the same head by integration

### A probability flow

Hold the logits fixed. The following ODE on the probability simplex starts from a uniform distribution.

$$
\dot p_i = p_i\left(s_i-\sum_j p_j s_j\right),\qquad p_i(0)=1/N .
$$

Direct differentiation of pᵢ(t) = exp(tsᵢ) / Σ exp(tsⱼ) proves the equation, positivity, unit mass and p(1) = A. Priors in s already act at t = 1. Alternatively start from normalized priors and omit their logarithm in s. This is a replicator equation, a gradient with the simplex's Fisher geometry. Euclidean gradient terminology in arbitrary coordinates would need qualification. The finite-dimensional right-hand side is smooth on a neighborhood of the compact simplex, so the stated solution is unique on this interval. See [the numerical checks](results/replicator.csv).

### A Euclidean gradient that a second model can sample

Take dᵢ = maxⱼ sⱼ − sᵢ ≥ 0. Write aᵢ = dᵢ / 8. The following separable potential uses real state coordinates. The physical interval for a read is t from 0 to 1.

$$
E(z) = -\sum_i a_i (z_i-z_i^3/3),\qquad
\dot z_i = -\partial_i E = a_i(1-z_i^2), \quad z_i(0)=0.
$$

Solving by separation or direct differentiation gives zᵢ(t) = tanh(aᵢt). This stays in [0,1) and has a unique trajectory there. Inverting the hyperbolic tangent yields

$$
u_i = \left(\frac{1-z_i(1)}{1+z_i(1)}\right)^4
     = \exp(-d_i),\qquad p_i=u_i/\sum_j u_j=A_i(q).
$$

The fourth power keeps the state away from its saturating endpoint for ordinary logit gaps. The choice of four is a numerical scaling convention. The zero gap contributes unit mass. The full potential is unbounded on the entire real line, but the specified trajectories stay in the invariant interval. This construction converts attention to an actual initial value problem, without having to exponentiate logits at read time. Conventional softmax is a powerful direct competitor.

**Two addresses.** Let the logits be log 3 and 0, with values “Jon” and “Noor”. The gaps are 0 and log 3. The second terminal state is about 0.13647. Its unnormalized mass is 1/3, giving probabilities 3/4 and 1/4. The solution computes the weights. The value attached to the winning address supplies the name. The same scores with the names exchanged return the opposite name.

**Implementation.** A separate diffusion network learned the velocity coefficients of this quadratic family from random gaps. It does not get the answer text. For amortization, the reader solves on 8,193 gap values from 0 through 32 and linearly interpolates the masses between neighboring entries. Each shape has R uniformly spaced velocity samples in z ∈ [−1,1]. Projected fourth-order Runge–Kutta uses 16 steps. Gaps above 32 are clipped for this lookup. [The native test](results/native.csv) and [the grouped test](results/compression.csv) count such cases. The mathematical identity has no clipping. The exact numerical field baseline uses the same lookup and integration. An analytic softmax baseline bypasses both. This special polynomial is deliberately simple. It would be unreasonable to infer performance on arbitrary nonlinear systems from it.

A normalized mass comparison is well conditioned if the summed errors are small relative to the total true mass. For nonnegative true masses u and approximate masses v with positive sums, adding and subtracting v / Σu and applying the triangle inequality gives TV(normalize(u), normalize(v)) ≤ ‖u−v‖₁ / Σu. Numerous small errors can still accumulate. At R = 2 both exact endpoint velocities are zero. The interpolated field is zero throughout and all scores tie. This is a concrete case where increased numerical resolution matters.

## 4. A book-level approximation without the full K,V arrays

A single original head normally sees only a model-defined context. In this experiment a local passage is encoded at a time. We also form an explicitly **virtual** global head by pooling first-head projections from the final layer across all narrative tokens of one novel. Each query can then see every key in the novel. This differs from running the original model with a full-book window at every layer. The full reference is evaluated in tiles, without writing the N by N matrix to disk.

Recursively partition keys along their largest principal direction at the median. At depth 0, 3, 6, 9 or 12 store only each cell's count n, mean key k̄ and mean value v̄. These are finite equation coefficients. A new q now uses the same potential as before with one term per cell and prior π = n. No original key-value pairs or cluster memberships are required to evaluate it. The value means destroy addressable member order. Use this representation to imitate a head response, never to claim an exact reconstructed novel.

**Why grouping can work.** Replace every individual k by its group mean while temporarily retaining its true v. Since all members of the group now receive the same logit, summing them is identical to using its count and mean value. The grouping is exact for equal keys. For a query let ε bound the maximum absolute individual logit perturbation. One bound is ‖q‖₂ maxᵢ ‖kᵢ−k̄ᵢ‖₂ / √d. Let V bound the value norms. Along the straight path through logits, the derivative of the weighted mean in any unit direction is a covariance between projected v and the logit perturbation. Cauchy–Schwarz bounds it by Vε. Integration gives a norm error at most min(2V,Vε) in exact arithmetic. The bound can be loose. Floating-point rounding, field prediction, lookup and integration contribute separately.

[experiments/comparisons.py](experiments/comparisons.py) also compares position-based grouping and ten uniform samples of the same size, with direct softmax for all three. Storing fewer terms can help even if the differential-equation solver adds no value. Related work includes [clustered attention](https://arxiv.org/abs/2007.04825), [Performer](https://arxiv.org/abs/2009.14794) and [WeightedKV](https://arxiv.org/abs/2503.01330). Their training and grouping rules differ from this pilot.

### Improve the equation at the same size

After testing the first head, we learned replacement **value coefficients** while keeping the grouped keys and counts fixed. This is a separate exploratory method. It directly addresses how to choose parameters for an equation that must imitate a queryable function. It uses no question relevance labels.

Let H contain the 512 mean keys and let B₀ contain the mean values. For each calibration query q, compute a row of 512 probabilities from qHᵀ / √32 + log n. Stack those rows into P. At encoding time only, let Y be the full head's true answers to those same calibration queries. Solve

$$
\min_D \|P(B_0+D)-Y\|_F^2+\lambda\|D\|_F^2.
$$

Setting the derivative to zero gives (PᵀP + λI)D = Pᵀ(Y − PB₀). A positive λ makes the matrix positive definite and the solution unique. Store H, n and B₀ + D. The memory has exactly the same shape as the uncalibrated one. The new values need not be averages of actual book tokens. This sacrifices the interpretation of a cell as a particular passage. The scalar potential of section 2 still applies to these new coefficients.

**No full-book reader at query time.** Construct P from 8,192 query projections sampled from The Call of the Wild. Choose the ridge factor on 2,048 queries from Through the Looking-Glass. The factors are powers of ten from 10⁻⁶ to 1, each multiplied by the mean diagonal of PᵀP. The teacher used to supply Y is the target novel's keys and values. The evaluation uses all positions in that target novel plus the tokens in its 36 study questions. The two test novels supply their own memories. The use of other books for probes prevents fitting to the actual evaluated query rows. These works share style and, in one case, an author. No independent corpus-level generalization follows.

For all twelve virtual final-layer heads, the fitted description is 1,598,190 bytes per book compared with 55,632,384 and 74,566,656 bytes of float16 K,V. Every narrative position is queried. The two references cover 44,022,360,924 logical query–key pairs across heads, evaluated by tiled scaled dot-product attention without storing full score matrices. The repeated one-head and twelve-head studies overlap and should not be added together as distinct corpus sizes.

| Query set | Alice direct | Alice field | Oz direct | Oz field |
|---|---:|---:|---:|---:|
| All narrative positions | 2.46% | 2.89% | 2.04% | 2.38% |
| Study question tokens | 2.33% | 2.97% | 1.96% | 2.55% |
| Same question vectors times two | 20.43% | 20.41% | 17.45% | 17.45% |

These are Frobenius errors relative to the complete teacher outputs. The two field errors on narrative positions are 6.69% and 6.13% if divided instead by the variation remaining after subtracting the mean teacher output. This second normalization checks how much a nearly constant output flatters the ordinary relative metric. All-head error means the square root of the sum of squared errors across heads divided by the square root of the sum of their reference energies. It is not a token error rate.

The response operator is useful only in its declared domain. Increasing the norm of every question vector sharpens the softmax and exposes the weaker representation of particular keys. The fitted head returns a contextual vector per query, not an instruction-following language model. Access to the original ordered Q sequence would be an additional input if reconstructing the original self-attention rows. [The runtime](src/response.py) accepts new query rows or a new string. [The downstream test](experiments/downstream.py) asks how those responses rank passages after averaging across positions.

The practical test matters. Average those global responses over narrative tokens in each passage and each question, excluding special tokens. Rank by cosine. The original global head and the fitted diffusion reader each locate marked evidence for 4 of 72 questions. They agree on the entire set of three returned passages on 65 of 72 questions. Final contextual states reach 42 of 72 in this pooling variant. One can approximate a mapping accurately even if the mapping is poorly suited to the target task.

## 5. Turn a query into evidence and a solution into tokens

The experimental story reader is distinct from imitating the native head. The reference model [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) was trained for sentence representations. We test which of its signals works for which purpose. Each contextual representation is local to a passage of at most 96 narrative WordPieces. The narrative positions of all passages are preserved. There is no claim of native full-book comprehension.

**A passage address.** Mean-pool the last contextual layer with valid special tokens, normalize, apply a fixed orthogonal rotation and round each coordinate times 48 to an integer from −7 through 7. Store two shifted coordinates per byte. Normalize the unpacked coefficient vector for the dot product. The query goes through the shared encoder once and uses the same rotation. Direct similarity s is the resulting dot product. This is compressed vector search, even though its coefficients are used in a potential. A cosine score is itself an excellent alternative for ranking.

**Two alternative equations.** The attention flow in section 3 uses either logits 10s or a weighted blend of four biases. The main pilot also asks whether a nonlinear field with related passages improves the ranking. For every cell i, take the indices of itself, the preceding and following cells in the chapter with clamped boundaries, and the most similar other coded cell in the book. Duplicates are allowed. Standardize s over cells of that book and scale. Multiply by 0.65 and clip to [−2.5,2.5] to obtain the four gathered biases bᵢⱼ. The standard deviation floor is 0.00001. Use w = (0.7,0.1,0.1,0.1) and ρ = 0.45.

$$
E_{B,q}(z)=\sum_i\left(\frac{z_i^2}{2}
-\frac{1}{\rho}\sum_j w_j\log\cosh(b_{ij}+\rho z_i)\right).
$$

$$
\dot z_i=F_i(z_i)=\sum_j w_j\tanh(b_{ij}+\rho z_i)-z_i,
\qquad z_i(0)=0.
$$

This is exactly −∇E. A tanh is the difference of the two softmax probabilities with logits x and −x. The neighbors affect b. Once those inputs are fixed, the evolving coordinates are independent. There is no recurrent exchange between passages. Rank by terminal z. Weighting b directly with w is the matched shortcut. Tanh saturates and can change the ranking, especially for strong individual evidence. The headline experiment [ranking.py](experiments/ranking.py) uses the nonlinear law. [The later comparison](results/flow_retrieval.csv) uses the attention-preserving alternative. They answer different questions.

**A smaller number of addresses.** At spans 64, 16, 4 and 1 we group adjacent passages inside each chapter. Each cell has a normalized mean and one representative passage nearest that mean, fixed before seeing the questions. Locating the right region and returning a passage that contains the evidence are distinct outcomes. Addresses from one level cannot recover all constituents of a group without extra coefficients.

### A bound on the solution error

Every coordinate of the fixed-point map T(z) = z + F(z) stays in [−1,1] and has derivative between zero and ρ. The Hessian of E has diagonal entries between 1−ρ and 1. Thus the equilibrium z* exists, is unique and minimizes the energy. Unit-step Euler iteration contracts by at most ρ. For an approximate velocity with uniform error δ on [−1,1], clip each update to the interval. Clipping is nonexpansive about z*, giving

$$
\|z_M-z^*\|_\infty \le \rho^M +
\frac{1-\rho^M}{1-\rho}\,\delta .
$$

Indeed each step's error is at most ρ times the preceding error plus δ, and the initial error is at most one. For linear interpolation, grid spacing h = 2/(R−1) and maximum nodal prediction error η, the elementary two-point interpolation remainder gives δ ≤ η + 2ρ² h²/8 because the absolute second derivative of tanh is at most two. This explains the floor under refinement. It gives no general bound on semantic loss.

An independent check at any computed state gives |zᵢ − zᵢ*| ≤ |Fᵢ(zᵢ)|/(1−ρ), by the mean value theorem. A gap between third and fourth scores larger than twice the maximum bound certifies the exact equation's top-three set in real arithmetic. The experiment adds a small numerical guard and compares with a 24-step reference. These are numerical checks with floating point, without machine-verified interval arithmetic. Agreement with the exact field does not imply the selected evidence is true.

### What the second AI model actually draws

The diffusion solver sees a four-number local equation description. It outputs nine Chebyshev coefficients for a velocity curve. Basis evaluation produces the vectors at any requested R along the state axis. A family of curves suffices because the equation separates. It is possible to draw arrows (1,F) in time versus state, but the integrator needs signed magnitude. A picture of normalized arrows alone loses speed unless one component or a scale is specified. New grid values predicted from a formula should be checked against the formula. Neither text generation nor an image is required to evaluate a known right-hand side.

Training uses random coefficient tuples, no novels. Gaussian noise is added to the scaled clean coefficient vector by cos(θ)c + sin(θ)ε, with one quarter of examples at pure noise. A three-hidden-layer, width 64 SiLU network predicts the clean vector from the tuple, the noisy vector and the sine and cosine of the noise angle. A fixed Gaussian seed and four deterministic [DDIM](https://arxiv.org/abs/2010.02502) reverse steps produce the field. The passage model used 24,000 batches of 384. A separate 9,000-batch model represents the quadratic attention flow. The regression control zeroes the noise and time inputs during training and uses one pass. Direct interpolation computes the same nine polynomial coefficients from nine true velocity samples. The latter is a particularly important control when the equation is cheap.

A direct instruction to [Qwen3 4B Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [four-bit MLX version](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit), asks for decimal velocity arrays at two resolutions on 24 equations sampled from the books. No calculator, examples or source book are supplied. This evaluates one frozen model and prompt. It does not evaluate every LLM, larger reasoning models, a tool-using assistant, a general image diffusion system or a model trained on arbitrary differential equations.

### The value channel

For a single mathematical system, concatenate address coordinates z with word coordinates u. Use an energy equal to the sum of an address energy and the ordered value energies. A query may request only the winning blocks because the equations separate. The requested output is the ordered token sequence attached to the winning position, or a mixture over positions. If a probability over token types is needed at offset h, set P(w | h,q) = Σᵢ pᵢ Pᵢ(w | h), with an explicit end-of-passage symbol for shorter passages. Our reader keeps complete passages in ranked order or chronological order. Blending the marginal winners at every position can create a sentence that never occurred.

One explicit block equation removes any ambiguity about what “one equation” means. Let j index passage addresses and a index ordered value coordinates, including position and bit or feature number. Let eₐ(uₐ) be the one-coordinate log-cosh energy above with its own four biases. With the optional scale envelope h defined below, set

$$
\mathcal E_{C,q}(t,z,u) =
-\sum_j \frac{d_j(q)}{8}(z_j-z_j^3/3)
+16\sum_a h_{\ell(a)}(t)e_a(u_a),\qquad
(\dot z,\dot u)=-\nabla_{z,u}\mathcal E_{C,q},\quad(z,u)(0)=0.
$$

Use the time interval [0,1]. For an ordinary read take h = 1. The z block computes attention, the u block evolves value coordinates for 16 units of internal time. These blocks can be solved independently or lazily. Rank addresses by the normalized masses of z and concatenate the tokens read from the corresponding u blocks using the stored offsets. The primary nonlinear ranking instead uses the log-cosh energy for both blocks and 16 update steps. The fitted global head experiment evaluates a different set of coefficients and returns a vector. It is not silently substituted for this passage reader.

* **Contextual read.** Use 384 values per ordered position. Standardize each coordinate using two other books. Clip to ±2.5 standard deviations and round to eight levels, encoded in three bits. Each coordinate uses the tanh equation with its current, previous, next and second-next level as biases mapped into [−1,1]. Boundary indexing wraps over the narrative. There are only 4,096 possible bias tuples, so the shared model generates and solves all possible local fields once per grid resolution. A ridge regression fitted on the other two books maps the solution vector and intercept to an estimate in the shared input vocabulary space. Select the highest dot product among all 30,522 normalized vocabulary rows. The exact book IDs are unavailable to this branch. A matched probe reads the same codes directly. The latent code remains a large, compressed version of per-token features.
* **Lexical read.** Center each unit input word embedding by the vocabulary mean and take the signs after 64 fixed orthogonal projections. The same transform is available in the shared vocabulary. Each bit is represented as ±1 and sent through the same stencil. At zero the magnitude of the signed velocity in the direction of the current bit is at least (0.7−0.3)tanh(1), so the unique root has that sign. This holds for the exact equation. All 16 learned sign cases are checked. The public 64-bit dictionary is injective for this frozen vocabulary, which is an empirical fact about these particular hashes. The dictionary supplies the inverse. The bits are effectively stored token identities. The direct inverse can skip the field.
* **Explicit baseline.** Keep passage offsets and a Zstandard stream of differences between ordered 16-bit tokenizer IDs. This gives exact normalized tokens. The reader also measures ordinary compressed IDs. Punctuation handling, Unicode normalization and lowercasing prevent a claim of exact edition reconstruction.

The native attention experiment separately retains all local queries, keys and values including special keys. It tests full coefficients and four-bit signed coefficients plus per-vector scales. All twelve heads are solved using the softmax flow and then concatenated into AV. A common linear probe asks how much word identity survives in this state. These tests are separate from the novel-level semantic search and from contextual inversion. [Embedding inversion research](https://arxiv.org/abs/2310.06816) also studies how text can be recovered from continuous representations. The input type, decoder, unit of evaluation and text lengths differ.

## 6. Can resolution itself mean a shorter story?

There are several independent knobs. Confusing them obscures the hypothesis.

| Knob | Mathematical change | Can it add evidence? |
|---|---|---|
| Display pixels | Draw the same field more often | No |
| R state nodes | Refine the interpolant of F | Can repair numerical misranking |
| Integration steps | Reduce time discretization error | Can approach the same solution more closely |
| Number of stored coefficients | Change the approximate book function | Yes, if computed from the source |
| Index span | Change the number of addressable representatives | Yes, if finer representatives exist |
| Output count | Select additional passages | Increases length by design |
| Encoded scale bands | Reveal deliberately assigned layers | Only what was encoded in each band |

A finer field can resolve two states that previously landed on the same grid approximation. It does not generally improve the differential equation. Re-estimating a better equation requires additional observations or an established approximation law. For an unconstrained right-hand side sampled at points x₁ through xₙ, adding any multiple of ∏(x−xᵢ) leaves every measured value unchanged. An image generated from the same uncertain observations supplies no independent measurement.

### A constructive multiresolution field

Here is a precise way to make part of the proposed effect real. This extension was designed **after** observing the fixed-budget results. It establishes feasibility under a chosen convention. It is not a prospective test of the original field.

1. Split a novel into 12 consecutive regions with nearly equal numbers of passages. At write time, ask Qwen to identify four specific eventful passages in each region, in priority order, without the evaluation questions or event labels. Parse distinct in-range IDs. Fill any gaps and all later ranks by choosing the location farthest from already selected positions. Compare with starting at the midpoint and with ordering by similarity to the overall book center.
2. Within each region, give rank k starting at 1 the level ℓ = ceil(log₂ k). Store the level of each passage. Its words are represented by their ordered sign coefficients. These assignments carry the editorial judgment.
3. For each value coordinate use its usual velocity F(u) multiplied by a time envelope. Set h₀(t) = 1. For ℓ ≥ 1 define hℓ(t) = 1 − cos(2π · 2^(ℓ−1) t). The equation is du/dt = 16 hℓ(t) F(u), starting at zero. Its time-dependent energy is the previous value energy multiplied by 16 hℓ. The trained generator supplies F. The sinusoid is an exact deterministic basis.
4. Sample h on m = 2ʲ equally spaced **left endpoints** of [0,1). Hold its value on each interval. Decode a position only if all its 64 coordinates move past the absolute threshold 0.1. Return visible passages in chronological order.

**Proof.** The average of exp(2π i f k / m) over k = 0,…,m−1 is 1 if m divides the integer frequency f and zero otherwise, by the finite geometric series. Taking the real part shows that the sampled average of hℓ is 1 for ℓ ≤ j and 0 for ℓ > j. Each independent autonomous trajectory can be reparameterized by τ(t) = 16∫hℓ. It runs for 16 units of internal time or remains at the initial state. The code integrates the active trajectory with 16 interpolated Euler steps and reuses the 16 possible local sign cases. Its minimum active magnitude is over 0.37 in the supplied test. Consequently each region exposes exactly ranks 1 through min(m, region length). Previously visible words stay fixed.

There is a price. The exact continuous-time integrals of all hℓ are one. Coarse visibility relies on designed sampling aliasing. Three left-endpoint intervals activate every level because no power of two is divisible by three. A phase shift can also break the convention. [Phase controls](results/phase.csv) show both failures. The same selection follows immediately from ℓ ≤ j. A direct progressive index is a simpler implementation. This construction shows how to align scale with salience, and exactly where the extra information and organization enter. The selected excerpts need not form a coherent abstractive summary.

For a more robust system, directly encode a hierarchy of facts, passages and exceptions, or use explicit low-pass projections with a declared basis and cutoff. Train salience or generation on independent summaries and reserve a second set of books for evaluation. [RAPTOR](https://arxiv.org/abs/2401.18059) builds a hierarchy of summaries for retrieval. [Matryoshka representation learning](https://arxiv.org/abs/2205.13147) explicitly trains nested feature budgets. Both are useful comparisons for intended semantic scale.

## 7. When could the field pay for itself?

Make a comparison only for methods that meet the same fidelity target. For a service with one-time encoding and setup cost C, read cost c and expected queries U, the cost is C + Uc. If a candidate has higher setup cost than its baseline and lower read cost, the break-even U is (C_candidate − C_baseline) / (c_baseline − c_candidate). If both costs are higher, increased demand cannot make the candidate cheaper. Count shared-model rollout separately from per-book coefficients, and charge for memory, latency or money in consistent units.

For this one-head sketch, an uncompressed float16 pair has 2 × 32 × 2 = 128 bytes per position. A pair of float32 means and one count costs 260 bytes per cell. The 512-cell file is 133,870 bytes including its container. It becomes smaller than the full float16 pair data at 1,046 positions. Requiring at least a tenfold reduction at that fixed cell count gives 10,459 positions. These arithmetic crossings say nothing about the error at those lengths. The shared field generator and query computation are separate, and direct softmax needs no learned solver.

The nonlinear reader needs one curve per independent address. Dense evaluation on R nodes is proportional to the number of addresses times R, with a constant number of operations per sample. A true grid on a coupled P-dimensional state with R values per axis has R^P cells. No such grid was built. A model emitting nine coefficients per coordinate can avoid materializing a raster. Any method that explicitly writes all P×R values must at least write that many numbers. The [stress test](results/stress.csv) counts actual evaluated numeric values, including repeated positions with different queries. The [head calculation](results/heads.json) counts query-key scores, a different object.

A field has earned its role only if it improves a relevant decision after charging for all required information, generation, integration and decoding. Good alternatives include [direct retrieval plus a language reader](https://arxiv.org/abs/2005.11401), [learned context slots](https://arxiv.org/abs/2307.06945), and direct attention on grouped keys. [Neural ODEs](https://arxiv.org/abs/1806.07366) parameterize a continuous change of state. [Fourier neural operators](https://arxiv.org/abs/2010.08895) learn function mappings shared across discretizations. [PDE-Refiner](https://arxiv.org/abs/2308.05732) uses denoising in physical prediction. None of those results by itself establishes lossless book memory or resolution-dependent summarization here.

The defensible remaining hypothesis is relational. A compact, order-aware memory may preserve the answers that matter to an explicitly chosen set of readers. Put scarce events, names, negations and provenance into protected channels. Evaluate on new works and on minimally different fictional worlds. Use a mathematical field where a matched comparison shows it improves one of those reads.

### Measured break-even for the fitted response

The [all-head timing check](results/end_to_end.csv) compares 256 supplied final-layer query rows at a time. It uses optimized PyTorch scaled dot-product attention for both full and grouped K,V, plus a matched NumPy comparison with a warm learned-field lookup. These are isolated vector-response measurements on this CPU. The memory budget and the quality contract must already allow approximate values.

| Across twelve heads | Alice | Oz |
|---|---:|---:|
| Additional partition, teacher probes and fit | 3.53 s | 4.35 s |
| Full K,V, optimized direct | 53.37 ms | 71.75 ms |
| Fitted, optimized direct | 0.89 ms | 0.87 ms |
| Fitted, NumPy direct | 7.56 ms | 7.64 ms |
| Fitted, NumPy field | 10.50 ms | 10.40 ms |
| Batches to offset fitting with optimized direct | 68 | 62 |
| Batches to offset fitting with field | 83 | 71 |

These are batches of 256 vectors, not numbers of human questions. The cost excludes common encoder work, fitting the shared diffusion model, warming the lookup, I/O and prose generation. The original full K,V reference is a much larger computation. Comparing only to that reference would conflate the effect of grouping with the choice of solver. The direct computation on the same small representation wins on this benchmark.
