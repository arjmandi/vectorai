# Can coupled dynamics serve as a compact text representation?

**Gate 1 only · 19 December 2026 UTC · exploratory, first specification.** The earlier [project review](../REVIEW.md) diagnoses a different system. None of its accomplishments or failures establishes this hypothesis. The old application benchmarks have stopped. No search for faster integration and no learned solver belong in this study.

## Claim and decision

For a fixed family of texts, finite record budget and frozen encoder, take an inverse problem. Given an attention or hidden-state response $Y_T$, find coefficients $\theta$ for **one coupled nonconservative dynamical system** whose unique solution gives an accurate approximation and supports meaningful answers. Count **every** bit of data specific to the text that reaches the reader. Include dimensions, scaling factors, initial and boundary conditions, any choice among settings, and rounding. An uncharged shared model must be identical across test texts and independent of their contents. Report its size separately. A benchmark question is external input, never a hidden extract from the relevant passage.

Two necessary tests use earlier novel projections and a new controlled semantic panel. Both are needed for a positive Gate 1 result. Require successful byte-isolated restoration, nontrivial use of coupling, strictly lower reconstruction error than the strongest budget-matched static control in each primary comparison, and strictly higher answer accuracy than the strongest static control on **each** of role binding, negation and composition. Use paired 95% limits in the claimed direction and simultaneous limits across the primary outcomes. Scores on the two panels measure different things. Do not claim that surviving both would show preservation of entire novels or eliminate the need for fresh validation. Show the frontier at all named rates. Secondary rates, ablations and follow-ups cannot replace a failed primary comparison.

If the teacher or the public answer decoder cannot perform a task, report the limitation at full precision. If the measured system loses, distinguish a counterexample for this family and rate from an impossibility for every differential equation. Do not open the next gate in either case.

## The equation to fit

For a ring of $J$ sites and $m$ channels per site, write $h_i(s)\in\mathbb R^m$ and public inputs $x_i\in\mathbb R^p$. Indices wrap. $P$ rotates the channels by one position. Put

$$
\begin{aligned}
h_i(0)&=0,\quad 0\leq s\leq1,\\
g_i(h)&=h_i+\tfrac14 h_{i-1}-\tfrac18 h_{i+1},\\
\partial_s h_i &= -0.7h_i +0.17(P-P^\top)h_i
        +0.09(h_{i-1}-h_{i+1}) + A_i\tanh(g_i(h))+B_i x_i+b_i,\\
u_\theta(x)_i &= [h_i(1)]_{1:d}.
\end{aligned}
$$

The fitted matrices $A,B$ and drift bias $b$ are the only text-specific coefficients. The second panel ties those coefficients across **every** statement. There is no fitted row per statement. At the first panel a site is a head, not a document token. All heads evolve together. Initial values are identically zero. Each coordinate influences neighboring coordinates. Information can pass between sites as the state evolves. A large fitted static drive $B x+b$ might by itself explain a good result. Include the same-weights intervention without recurrent and transport terms, and separately optimized static models at the full budget. Compare both before giving the dynamics credit.

This is a finite-dimensional inverse problem in the sense of [Neural ODEs](https://arxiv.org/abs/1806.07366). Use one fixed classical integration rule for fitting and reading, with a higher-quality independent computation solely as a numerical correctness check. Fit against the teacher rather than generated answers. No second AI model approximates these fields at this gate.

## Two panels

**Natural-language attention.** Reuse the hashed MiniLM projections from [four novels](../zoom/RAYS.md), 537,196 positions total. For each query-token projection with 12 heads of 32 components, $Y_i(q)=\operatorname{softmax}(K_i q_i/\sqrt{32})^\top V_i$. Use the actual whole-book keys and values only on the writer and evaluator sides. Train on 4,096 directions from *The Call of the Wild*, validate on 512 from *Through the Looking-Glass*, evaluate on all 10,912 question-token rows from 406 [NovelHopQA](https://aclanthology.org/2025.emnlp-main.1328/) questions against each of the four books at ordinary strength. No title selection or retrieval task. The held questions were seen in earlier studies but never enter the new coefficient fits. This is the response of one virtual, unmasked attention layer using local contextual projections. It does not represent every transformer layer.

Give each record **32,768 bytes** per novel. Also study 16,384 and 49,152 bytes. Report root relative squared error, pooled over all components, per novel, and after centering by a calibration-only common response to expose near-constant predictors. The primary metric is pooled root relative squared error. Compare original arrays, fitted static key and value clustering, scalar quantization, a truncated SVD with a budgeted representation, direct nonrecurrent networks and the response of the fitted DE. Test strengthened static versions rather than forcing them to keep every row if the budget precludes it.

**Controlled semantic fidelity.** Use the English 1k version of the public [bAbI tasks](https://arxiv.org/abs/1502.05698), archive v1.2. Use all 1,000 test questions for each of task 5 (role binding in transfers), task 9 (negation) and task 2 (composing a person's movement with possession of an object). For each task make a single ordered text by concatenating its statement lines with a newline after each. Remove all question lines, numbering, supporting indices and answer labels. The encoder reads the statements only. The reader receives a question and the length in statements of the prefix to which that question applies. This is a query coordinate. It conveys no supporting address, answer, sentence text or story offsets. No question-specific data enters the fitted record. The state may depend on the complete fixed collection, including later statements. This is offline representation, not a causal forecasting benchmark.

The target is a fixed-dimensional projection of the contextual states of a [frozen MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for each unmodified statement. Use only training statements to establish a shared projection and decoder. They cannot change with the test text. Use a public analytic position code including sine and cosine at frequency one and other fixed frequencies. Couple all statement states with the same equation coefficients. Decode the solution into facts and compose them with a deterministic shared interpreter. No raw-word recovery or open-domain comprehension claim. Include the uncompressed reader, a no-text control, order interventions and a genuine static position network. Verify answer direction under role and polarity changes and compositional use of the two facts. Flag any synthetic supplement.

Set the primary byte cap to **2% of the UTF-8 statement text**, rounded up to a whole byte. Also study 4% and 8%. Include both record-specific and training-only shared quantizers. Report reconstruction and question correctness on all examples, keeping missing and unsupported outputs as errors. Semantics and errors belong to the same restored trajectory. A regularity of the teacher alone cannot be presented as a property of the DE.

## Evidence standard

* Freeze the teacher, layouts and reader protocol before using test answers. Select no architecture or hyperparameter using the measured test performance. Classify later probes as exploratory. Report failed and successful designs, and identify any changes made after seeing outcomes.
* Each budget is an upper bound common to all arms. Save fixed-size records padded with zeros, report **useful and padded** sizes, and maximize supported dimensions within the same cap when the method allows it. Count the encoder and shared dictionary separately. Preserve common assets independently of target text. Compare to UTF-8 bytes and the actual representation size, and never describe them as the same denominator.
* Give 10,000 paired resamples by whole story on bAbI and by question within source title on the natural-language panel. All four responses to a question travel together. Recompute the best rival in each draw. Intervals are conditional on the fitted collections. Show simultaneous Bonferroni limits over one attention metric, three statement-reconstruction metrics and three answer metrics. Burden of proof is on a positive result.
* Compare a [direct implicit representation](https://arxiv.org/abs/2103.03123) with the dynamics. Prior work on [shared compression](https://arxiv.org/abs/2201.12904), [periodic features](https://arxiv.org/abs/2006.09661) and [attention matching](https://proceedings.mlr.press/v306/zweiger26a.html) motivates the controls. Our tasks, encoders and budgets have different meanings. There is no general state-of-the-art claim.

The archive is available from the [public dataset mirror](https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz). Its SHA-256 digest is `84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c`. Before this specification I inspected the training grammar, the test split sizes, unique statement counts and the existing novel records. I have not inspected any new test grades.
