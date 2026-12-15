# What would have to change for Vectorai to win?

The objectives are **semantic zoom**, **drastically cheaper repeated inference** and **adaptive computation**, in that order. The research priorities below are scientific, architectural and engineering. The [evaluation plan](PROTOCOL.md) keeps the success criteria fixed. The [findings](README.md) distinguish tests that passed these criteria from narrower improvements. The comparison reflects material checked on 13 December 2026.

## Starting point

Take a book about a library trial. A good short view might say that a new evening collection service is being tested. A closer view should explain that the south entrance needs an inspection. A reader who asks whether that entrance is open on the first Friday needs the exception in the short answer itself. A summary ordered by global salience could omit it. Finer numerical sampling of the same salience scores cannot repair the omission.

The earlier [book study](../bookfield/README.md) tested attention-level compression, content recovery and field generation on two novels. Replacing a layer with a compact approximation was possible. Repeatedly drawing a more accurate field for that approximation lost to evaluating the approximation directly. Evidence recall also lagged. These observations lead to different experiments at three levels.

## 1. Scientific priorities

### 1.1 Specify which questions distinguish two documents

For a fixed family of questions and answer losses, two documents can share a memory only to the extent that the allowed errors tolerate their different answers. Shortening a representation of attention weights can leave the values, positions and roles undefined. An affirmative sentence and a correction can have very similar embeddings. Methods that discard those distinctions face an information limit before any solver runs.

**Proposal.** Keep reversible text addresses, a probabilistic relation between passages, and optional typed facts with an explicit scope. Require an exact quote path even if the answer is generated. Test direction, polarity, exceptions and adjudication of conflicting evidence separately. The [controlled role experiment](results/roles.csv) demonstrates the benefit of typed distinctions when the grammar is known. Its ceiling is built into the grammar. Broad language remains an extraction problem.

### 1.2 Separate meaning, computation and display

A request has three independent controls. A target level says what the reader wants to learn. A risk or cost budget controls how much work is justified. A numerical tolerance controls the accuracy of the solver. Conflating them makes high resolution look like knowledge generation. The [field experiment](results/field_resolution.csv) changes numerical resolution without changing the source. It includes a corrupted parameter control and a deliberately difficult event test.

**Proposal.** Learn an order of admitting evidence, then encode reveal times as a gradient flow. Compare with direct integer tiers and a closed-form integral. Reward useful new content, preserve the original source address and expose dependence on earlier clauses. Keep the same question at every detail level. A generator should be assessed on both vector error and decision error. Visually plausible arrows can be inaccurate at precisely the few boundaries that matter.

### 1.3 Account for the cost of committing to an early summary

Independent high-quality short and long summaries need not be nested. One early sentence can consume words required later by two different ideas. An unrestricted independent optimum can always imitate a nested policy. That observation rules out universal domination. It does not settle whether a better learned policy can beat competing implementations. The [counterexample and proof](THEORY.md#4-a-nested-reader-and-a-genuine-generated-gradient-field) explain the distinction.

**Proposal.** Estimate each sentence's gain conditional on the current text. Estimate the future budget price of admitting it today. Compare a local greedy policy, a forecast across levels, a continuous relaxation and bank-first rewrites. Track both the word cap at each view and how many new source words were ever opened. Report any penalty needed to make stability worthwhile instead of declaring that readers intrinsically value it by a chosen amount.

### 1.4 Model the relation that makes an answer complete

One relevant excerpt often fails to support an answer. Two passages can both score highly by repeating the same name. A second passage explaining a dependency may share few words with the request. Improving top-one retrieval cannot remove this failure. Prior work includes proposition paths in [PropRAG](https://aclanthology.org/2025.emnlp-main.317/), offline bridge construction in [IndexRAG](https://aclanthology.org/2026.findings-aacl.175/) and explicit checks for missing evidence in [S2G-RAG](https://aclanthology.org/2026.acl-long.1185/).

**Proposal.** Score an unordered set where the data really have two supporting titles. Derive a probability over these pairs and choose the decision for the intended loss. Use directed title mentions, then shuffle the links within each question while keeping the individual texts fixed. For unknown numbers of required passages, model the probability of complete support separately from average recall. Offer a path to the missing source even when the question is expensive. The experiments use [HotpotQA](PAIRS.md) and [QASPER](TRANSFER.md) to expose the difference between these tasks.

### 1.5 Couple certainty to the actual answer

Recovering the exhaustive model's decision, recovering a reference source, producing the correct words and preserving a claim are four different events. Softmax can be very confident when every option is wrong. An unanswerable question makes this visible.

**Proposal.** Use upper bounds for exact ranking and separate calibration for disagreement, answerability and entailment. For uncertain or missing facts return the evidence and decline to assert an answer. Simultaneous calibration protects against taking many chances to stop. Its statistical assumptions can fail under distribution shift. The work draws on [threshold aggregation](https://arxiv.org/abs/cs/0204046), [CALM](https://arxiv.org/abs/2207.07061), [conformal risk control](https://arxiv.org/abs/2208.02814) and [early exit with corrupted contexts](https://proceedings.mlr.press/v306/wynn26a.html). These are established ideas. No priority claim is made for those theorems.

### 1.6 Treat cost as a decision with an explicit alternative

An adaptive policy has to beat a random mixture of fixed budgets, which can buy fractional work on average without learning anything. It must then beat cheap rules that use the same available signals. [Know Before You Fetch](https://arxiv.org/abs/2606.29959) makes this distinction central. [Optimal Re-Ranking Depth](https://arxiv.org/abs/2611.05908) and [Margin-Gated Cascade Reranking](https://arxiv.org/abs/2611.38368) motivate looking beyond one fixed depth.

**Proposal.** Match mean verified passages, tokens, displayed evidence and real service cost separately. Compare against a favorable fixed-policy frontier on the actual test distribution. Shuffle per-question budgets, compare simple score-gap and confidence rules, and report late evidence as its own group. Allocate a global budget by solving for the next best marginal improvement. When benefits are complementary, use groups of passages with a common marginal value and report the gap to a continuous upper bound.

## 2. Architectural priorities

| Obstacle | Design tested or specified | Decisive test |
|---|---|---|
| A single global vector erases identity and order | A question selects an equation over a finite dictionary of source addresses. The value channel contains the evidence needed to recover exact words. | Reverse roles, move an exception and ask a question whose answer changes. |
| A full book has too many possible interacting states | Retrieve a small set with lexical and dense terms. Apply a higher-cost interaction only to candidates still able to win. | Report the fraction of correct sources excluded before the field begins. Widen retrieval separately from numerical resolution. |
| Independent rankings miss links | Couple passages in a pair state or estimate coverage and completion for a prefix. | Compare single passages, set coverage, explicit links and shuffled links. Count every pair score. |
| Expensive scores have no useful upper bound | Parameterize a correction with a known range, or compute an upper envelope over the missing feature of a trained ensemble. | Compare to the exhaustive version of the identical scorer, then to the strongest unrestricted rule at equal cost. |
| The first reader call is mandatory for a fresh span | Store known address payloads where possible. Give the first proposal a two-sided certificate. Where a span still has to be decoded, store the initial transformer states. | Charge representation size, initialization, first read, any fallback and final answer. |
| Repeated execution of the source model | Split the network, store phrase boundary codes or keep a reusable attention prefix. | Compare distinct questions on a warm collection. A repeated identical query would be an answer cache. |
| Quantization changes the winner on near ties | Fit a question-weighted low-rank map, rebalance coordinates and retain extra precision for important bands. | Compare score error, exact address and span agreement, and held-out F1. |
| Generating prose can add unsupported facts | Make the source interval accessible at every level. Prefer an exact extraction when the user asks for an exact fact. | Score passage identity, literal quotation, answer match and abstention separately. |
| One-time preparation grows with every update | Content hashes, immutable passage IDs, versioned coefficient sets, invalidation of neighboring links and summaries. | Measure a corrected edition and verify that no stale quotation survives. This lifecycle is a design requirement for a service and remains untested here. |
| A score calibrated on one distribution becomes overconfident | Keep a protected operating point, track work and refusals on new data and permit the entire list to be read. | Evaluate the frozen policy without retuning on new texts. A full fallback still cannot find a source outside the shortlist. |
| A fixed candidate count fails on multi-hop evidence | Coarse retrieval followed by query-specific evidence expansion, with a separate signal for incomplete support. | Evaluate completion within a matched word budget and avoid giving the reader the answer type or number of required arguments. |
| Abstractive and extractive readers answer different questions | Expose distinct interfaces for quoted answers, progressive extracts and generated summaries. | Never rank a span reader as a substitute for unrestricted generation by dividing their raw runtimes. |

### How the comparison relates to current systems

| Family | What a serious competitor already does | Comparison in this repository |
|---|---|---|
| Continuous and multiscale summarization | [SciZoom](https://arxiv.org/abs/2603.16131) supplies three different scientific summary targets. [ZoomRAG](https://aclanthology.org/2026.findings-acl.1643/) traverses multiscale graphs. | New chronological panels from the [public dataset](https://huggingface.co/datasets/hanjang/SciZoom), with separate scales, word caps and rewrite controls. No official benchmark ranking is implied. |
| Prompt compression | [BRIEF-Pro](https://aclanthology.org/2026.findings-acl.696/) trains query-conditioned synthesis. [EnComp](https://aclanthology.org/2026.aacl-long.39/) estimates incremental utility with an encoder. [AdaMem](https://arxiv.org/abs/2609.22100) varies the number of learned memory tokens by passage. | Learned sentence gains and evidence allocation use original addresses. A generative control checks rewriting. These other systems were reviewed, without claiming their training results were reproduced. |
| Efficient phrase and passage retrieval | [DensePhrases](https://arxiv.org/abs/2012.12624) moves phrase representations offline. [WARP](https://arxiv.org/abs/2501.17788) is an optimized multivector retrieval engine. | A local DensePhrases-style scorer uses the [released QA weights](https://huggingface.co/princeton-nlp/densephrases-multi-query-sqd). BGE, BM25, late interaction, MS MARCO and the [Ettin family](https://huggingface.co/blog/ettin-reranker) are evaluated directly on common candidates. This is not a WARP throughput test. |
| Reading and early exit | [SkylineBuilder](https://aclanthology.org/2020.sustainlp-1.9/) redistributes computation across documents. [Adaptive-k](https://aclanthology.org/2025.emnlp-main.1017/) uses a score drop. [Adaptive Re-Ranking](https://arxiv.org/abs/2606.25249) studies routing. | Fixed depths, their random mixtures, direct threshold, confidence, normalized gap and steepest-drop controls, plus a bounded scorer. The [adaptations](experiments/routing_controls.py) use the local candidate list and output contract. |
| Reusable source computation | [DeFormer](https://aclanthology.org/2020.acl-main.411/) separates lower layers. [Decoupled QA](https://aclanthology.org/2021.ranlp-1.44/) includes distillation and cache compression. [Length-Adaptive Transformer](https://aclanthology.org/2021.acl-long.508/) reduces token work inside the network. | The split-reader study benchmarks the quality cost of moving attention offline and charges the new state cache. Token dropping remains an alternative. |
| KV reuse and learned memory | [Cartridges at Scale](https://arxiv.org/abs/2606.04557) explores modular learned caches. [RefineKV](https://arxiv.org/abs/2611.28171) derives attention-error bounds. [KV-Repurpose](https://arxiv.org/abs/2610.13060) studies non-prefix reuse. | Greedy Qwen3 inference with shared token prefixes is the generative control. No equivalence between a saved passage embedding and a generative KV cache is assumed. |
| Multi-hop search | [Beam Retrieval, Table 3](https://aclanthology.org/2024.naacl-long.96.pdf#page=7) reports 97.52% pair exact match and 98.68% F1 on HotpotQA development. [PRISM](https://aclanthology.org/2026.emnlp-main.1764/) uses iterative agentic retrieval. | Report results on all 7,405 validation pools and identify the remaining gap to a published strong reference. No direct speed ratio with external hardware and no claim that this one paper defines the current world record. |

Public preprints are cited as descriptions of competing approaches. The local measurements use different models and workloads. Only same-data runs and worked mathematical examples are evidence for the numerical comparisons reported here. The following dataset pages document the underlying tasks. Local scoring changes are in the [reproduction guide](REPRODUCE.md).

- [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) normally supplies a paragraph. Here the reader searches a collection without a gold-paragraph hint.
- [MRQA](https://github.com/mrqa/MRQA-Shared-Task-2019) provides standardized QA data. Three development collections are turned into new search panels with overlapping windows.
- [AdversarialQA](https://huggingface.co/datasets/UCLNLP/adversarial_qa) supplies harder questions. Many of its source paragraphs are shared with SQuAD.
- [QASPER](https://aclanthology.org/2021.naacl-main.365/) provides research-paper questions and evidence. Only exactly located textual evidence enters the measured union.
- [HotpotQA](https://hotpotqa.github.io/) supplies two-title supporting evidence. The distractor setting puts both titles inside a supplied pool.

## 3. Engineering priorities

| Bottleneck | Intervention and acceptance test |
|---|---|
| Re-evaluating the same expression at every mesh site | Work with event times or an integral bound. Compare with a cheap analytic direct solver, vectorized quadrature, fixed-degree polynomial, lookup table and native code. |
| Full-field memory grows exponentially in joint dimension | Exploit factorization into scalar channels or a shortlist. A dense grid of 32 points for each of 16 coupled coordinates has $32^{16}=2^{80}$ sites before storing even one vector. Factorization is an assumption and must be retested when interactions matter. |
| Adaptive decisions fragment a batch | Group requests by active depth, pack by sequence length, measure work and elapsed time. Verify effects of changed padding in half precision. Keep a single-request check. |
| A high-accuracy verifier moves the bottleneck to the front of the chain | Time retrieval, the first answer and the remaining work separately. Include direct policies using the same front end. Reusing the index is common to both. |
| A service can report implausibly low cost by counting hits on identical questions | Deduplicate exact requests, keep warm-up strings disjoint and time new model calls rather than replaying a score table. Count one-time write and reload. |
| Materialized caches are large | Record archive bytes, float expansion at load, shared checkpoint size, peak resident memory, cold and warm costs. A smaller component does not imply a smaller system. |
| Model, topic or language shift | Track unsupported replies, late misses and refusal rates. Include increasingly hostile contexts. No generalization to long novels in other languages, multiple tenants or live editing follows from static English panels. |
| Evidence may be missing, contradictory or stale | Retain edition, source ID and exact offsets. A confidence threshold cannot replace a scope or provenance check. Make the uncertainty visible and test abstention. |
| Correlated labels and repeated tuning inflate claims | Select on earlier groups, report every failed arm, retain independent papers or question sets, and distinguish between a paired interval and a simultaneous guarantee. |
| A competitive control appears after the first experiment | Add it to the comparison. Preserve the earlier result, cost definition and failed target. A comparison against the same coefficients evaluated directly is mandatory for assigning credit to a field. |

**Research decision.** Use the mathematical field where it makes an uncertainty bound or a commitment constraint explicit. A production candidate earns credit for end-to-end advantages above the direct calculation of those same decisions. Reintroducing a learned drawing step requires a family of expensive fields with reusable regularity, a numerical error budget linked to the requested fact, and evidence that direct evaluation costs more at equal quality.
