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

### When an unread passage could still change the result

- **Scientific.** [Optimal Aggregation Algorithms for Middleware](https://arxiv.org/abs/cs/0204046) studies which entries need to be accessed to identify the best aggregates from sorted lists. Work on [verification under explorable uncertainty](https://arxiv.org/abs/2512.17116) distinguishes a feasible reading policy from the cheapest certificate given all the observations. Vectorai uses that distinction for a different object, a nested sequence of word windows with exact scores. An unknown site's support can extend over many possible phrases. Its best possible contribution depends on the geometry of the proposed windows. [The overlap bound](THEORY.md#790-how-valuable-can-a-single-unread-neighborhood-be) and [the verification problem](THEORY.md#795-an-exact-inspection-bound-that-depends-on-local-crowding) use this structure. The comparison gives no basis for a general claim of first discovery or optimality of the online policy.
- **Architectural.** [AcuRank](https://proceedings.nips.cc/paper_files/paper/2025/hash/25d19cd0e9cc24869b1ed5669ea2fc83-Abstract-Conference.html) estimates uncertainty over ranking and directs further listwise comparisons accordingly. [EviRerank](https://aclanthology.org/2026.findings-emnlp.704/) budgets blocks and adds a summary cue to prepare input for a document reranker. [RRK](https://aclanthology.org/2026.emnlp-main.1336/) teaches a reranker to operate on compact document representations. These are relevant alternatives when the task ends in a ranked document. The [book study](GUTEN.md) additionally requires specific consecutive words with nested source addresses. The main new comparison asks whether optimizing where the quotation starts improves on placing a common center anywhere in the same book, with the same model estimates. A claim about listwise reranking would need the same retrieval task, candidate sets, weights, data and serving costs.
- **Engineering.** The [one-read service](evidence/QUEUE-LIVE.md) took 166.98 seconds to deliver answers on three familiar collections while the fastest qualifying competitor needed 166.80. Even eliminating the entire small proposal would save only 4.75 seconds. The [book timing plan](GUTEN-TIMING.md) separates preprocessing, finding relevant neighborhoods, predicting complete phrases and reusing a solved view. It counts every model invocation for a new question and distinguishes the proof about a fixed model response from what actually happens at a new batch shape.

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

## Whole-book evidence and the cost of a view

**Science.** A question can induce an equation over possible displays. For one contiguous interval the derivative of visible evidence is a signed sum of events. [Planning nested views](THEORY.md#763-the-derivative-of-evidence-visible-through-a-sliding-window) preserves the event structure. [The 60-book test](evidence/GUTEN.md) finds a small advantage over optimizing one focus at all widths. A second design pays for each jump in the text, with the [exact price field and hard-budget calculation](THEORY.md#798-paying-for-an-address-by-extending-each-interval). [Multiple quotations](evidence/BIND.md) helped but a direct greedy order remained competitive. That distinction is important when evaluating necessity of the differential equation.

**Architecture.** The reader can separately predict midpoints and extents. A candidate has a known range of possible midpoints. A displayed excerpt touching any word in that range might still recover a very short phrase. Incorporate that uncertainty into the upper equation until a new observation resolves it. [The minimum cost of exact decisions](evidence/GUTEN-INSPECTION.md) for all 1,800 test questions exposes a small remaining opportunity in reordering and a large one in obtaining cheaper, tighter bounds. [Whole-book ranking](evidence/GUTEN-RETRIEVAL.md) compares additive propagation, pair scores, vector search and three modern rerankers.

**Engineering.** One million [synthetic phrases](evidence/BIND-SCALE.md) establish capacity of the price solver. They do not sample the language model. At book scale the event calculation shrinks a 3.57-second dense selection to less than 90 milliseconds, yet the [live adaptive test](evidence/GUTEN-LIVE.md) still takes 61 seconds. Its 17.83% neural input share buys only a small speedup relative to the strongest qualifying fixed competitor. Improving the expensive model input and the cost of preparing unobserved hypotheses matters more than a faster integrator.

## What changes the cost of deciding?

**Science.** A proof of the same words for all legal replies leaves little room for savings. The [minimum cost with hindsight](evidence/VETO.md) was 95.47% of the earlier adaptive bill. Estimating the unseen replies instead changes the objective. Against the [best mixture of 65 fixed readers](evidence/DEFER-PRICES.md), the two-round rule recovered an extra 1.56 points at equal neural input. At the same evidence floor, the mixture used 1.50× that input. We need to predict which observations would repair a missing fact and which would displace one already present.

**Architecture.** Treat neural inspection and locating the most likely exact quotation as separate decisions. Defer the location forecast using an upper bound until it can affect the best view. At a fixed three reads, this change alone [cut the live cost from 63.37 to 29.69 seconds](evidence/DEFER-LIVE.md) without moving a single excerpt. A faster control also benefits. The proposed adaptive system must beat that improved control.

**Engineering.** Joint calls and their preparation took 15.58 of 27.82 seconds in two rounds. The next design must save 10.25 seconds against a fixed reader whose total was 35.15. A smaller common index can change the cost of the first batch. Reducing the number or size of the joint calls while maintaining the evidence is necessary to improve the repeated workload when the other costs stay fixed.

## Why a cheaper field can cost more to read

**Science.** [The product and box test](evidence/SPARSE.md) separates knowing which query terms occur near one another from the particular law for their interaction. Counting near terms had nearly the same first-hit rate as solving for every product of distinct clues. A richer shape cannot distinguish stories with exactly the same measured clues. The next comparison needs a second source of information about nonidentical words, plus the same direct control at matched resolution.

**Architecture.** [All 195 policies without book embeddings](evidence/SPARSE-VIEWS.md) failed the quotation floor. With the previous position law alone, 133 of 1,501 literal matches had their midpoint outside the selected regions. A writer could project a shared model's vocabulary before integrating each local field. For a linear spatial law that is exactly equivalent to integrating the full-dimensional vectors and projecting afterward, if we retain the correct norms. The representation still needs an address stream. It discards distinctions between equivalent inputs to the readout.

**Engineering.** [Moving the contextual encoder to the GPU](evidence/SPARSE-WRITE.md) saved over 3,250 seconds of preparation on one device. The [new search for exact peaks](evidence/SPARSE.md) saved about eleven seconds across 100 books. Comparing those numbers without accounting for the different tasks and sizes would give no estimate of the actual benefit. The relevant comparison charges the stronger writer and all processing of fresh questions at the same evidence target. See [the break-even condition](THEORY.md#815-how-to-charge-a-common-writer).

## Retain the rule for producing a view

The [equivalent representation of possible quotations](evidence/PUNCT.md) is a useful test of the original idea. The output is much larger than the rule that determines it. An explicit list of all permissible pairs was unnecessary. Punctuation categories, two counts per block and a midpoint inequality exactly reproduce the ordered list. The [proof](THEORY.md#824-what-two-bits-preserve) also identifies the limit. The codes contain neither the words nor the question that will determine which pair deserves attention. With all existing content still charged, storage is 2.15 times smaller. Whether another structured part of the book memory admits an equally useful reduction is an open question.

## What is the correct order of projection and integration?

**Science.** A question can turn a high-dimensional source field into a scalar field before solving an equation with fixed linear coefficients. If the denominator of the cosine has already been computed, [the same scores follow](THEORY.md#820-project-before-solving). An input-dependent nonlinear transformation of the field can prevent this exchange. With a fixed source, [reversing a passage](THEORY.md#822-what-extra-positions-can-reveal) can leave all symmetric maxima unchanged. Querying the maxima alone cannot recover all relationships.

**Architecture.** The [new local field](evidence/RADIAL.md) beats averaging across the entire passage when used alone. Adding three such scores to a good combined rank made the first result worse. Learning how to use these scores for a final excerpt recovered some evidence. [The remaining gap](evidence/RADIAL-VIEWS.md) was greatest in the longest view. The experiment isolates positional variation of static word vectors. It does not show that learning each word's sense from its surrounding text is dispensable.

**Engineering.** Keeping norms for every location can exceed the direct vector memory saved by the projection. The comparison needs to include vector precision, how many scales will be queried and how much work is spent writing those norms. Preparing a single contextual state for each token, then integrating at multiple scales, is a different way of sharing a book calculation.

## Context before or after cutting the passage?

**Science.** When every word already has a contextual representation, the fundamental theorem of calculus allows two samples of [one primitive](THEORY.md#825-a-primitive-for-the-contextualized-book) to specify any interval sum. A missing endpoint admits an explicit perturbation that the other samples cannot reveal. Normalization introduces a second difficulty when a phrase contains opposing directions. The missing endpoint and the instability from a small norm have different remedies.

**Architecture.** The [one-pass study](evidence/POOL.md) compared the same two scales using independent passes, [late chunking](https://arxiv.org/abs/2409.04701) with overlaps and integration of smaller directions. The benefit depended on the encoder. On Bekko the first two methods differed by only one hit in 1,800 questions at rank one, with 69 changes of outcome. BGE micro lost 39 successes with the same change. A one-pass construction can be suitable for one representation and destructive for another.

**Engineering.** [The rarest validation errors](evidence/POOL-VIEWS.md) determine which fixed counts and policies clear a threshold. Increasing the number of fixed alternatives lowered the price of reaching a given quality, even though no adaptive choice changed. A warm speed comparison must include that new competition. The [reuse interval](THEORY.md#828-all-possible-reuse-counts-in-a-single-interval) handles changing comparators across every reuse count under constant processing prices.

## Who benefits from a faster implementation?

**Science.** A compact preparation can reduce cost most when a book is used least. Under shared constant prices, [the interval proof](THEORY.md#828-all-possible-reuse-counts-in-a-single-interval) checks every possible reuse count. The one-pass reader doubles speed against the older two-round service for the first ten 30-question batches under the fitted model. The same test against the fastest fixed choice fails at every reuse count.

**Architecture.** Separating scoring from deciding makes the cost of each explicit. In the [30-service test](evidence/POOL-LIVE.md) evaluating fewer regions one at a time could still cause more batches. An adaptive reader has to choose both how much information to acquire and how to ask for it. Even eliminating every operation outside the neural calls has a [finite ceiling](THEORY.md#836-when-can-optimizing-the-host-alone-double-service-speed).

**Engineering.** Reuse the query’s posting lists within a call. Compute tied ranks once. Evaluate the original numerical trees in blocks, preserving the input conversion, comparisons, leaf scores and summation order. [V-QuickScorer](https://pages.di.unipi.it/rossano/assets/pdf/papers/SIGIR16A.pdf) already studies vectorization over documents. The [measured savings](evidence/SPRUCE.md) refer to one host implementation and to this LightGBM baseline. Access to the same acceleration is essential for every fixed competitor.

## What is the semantic unit of a finer field?

**Science.** A stable ordering can survive errors in a score. A different ordering can still select the same visible words. The [controlled comparison](evidence/GROVE-VIEWS.md) varied the resolution of the same encoded passage while freezing its decoder. More cells and a more accurate approximation did not consistently improve the count of complete quotations. In future comparisons the target at a finer scale should say which detail is missing and how it can be verified.

**Architecture.** Score both individual question tokens and the pooled question against a small array of local directions. Combine a distribution per token with the pooled distribution and integrate it over each phrase. This use of fine-grained comparisons relates to [ColBERT](https://arxiv.org/abs/2004.12832) and [dense phrase retrieval](https://arxiv.org/abs/2012.12624). It does not duplicate their training or their answer targets. Keep the existing ranker as a control with no additional cells.

**Engineering.** Uncertain comparisons are costly when the decoding procedure has to fetch entire vectors after buying most of a compressed estimate. The [one-to-four correction experiment](evidence/GROVE.md) increased accuracy but paid 9% extra for exact agreement. A useful next test is a sequence of nested encodings that only pays for additional bits and can certify a choice before reaching the finest level.

## Can we choose the right resolution cheaply enough?

**Science.** A useful stopping rule identifies the decision that matters and excludes all rivals that can no longer change it. The [exact local comparison](evidence/WILLOW.md) reuses the known leading bits of each direction. The [projection bound](THEORY.md#840-a-tighter-interval-from-the-length-of-a-direction) reduces unresolved rivals yet raises the total cost of the proof. A successful answer task requires a stopping rule for the excerpt and an independent score against the source.

**Architecture.** Lower numerical precision, fewer directions, fewer jointly read regions and fewer layers buy different things. In the [thirteen-network study](evidence/BIRCH.md) training a shallower reader on intermediate changes helped at eight layers and hurt at six. The [crossed comparison](evidence/BIRCH-CROSS.md) attributed a change in the teacher's hit labels to the fitted scoring rules. Keeping original and repeated teacher controls helps separate fitting sensitivity from changes to the neural model.

**Engineering.** The [two-round reader](evidence/SPRUCE-LIVE.md) took 18.70 seconds, including 15.97 seconds for neural calls. Hitting a 10.17-second target at the same host cost would leave only 7.44 seconds for those calls. A weaker early read must therefore be inexpensive and selective, or reuse its work in the final model. The same constraint applies to precision. In memory, one vectorized scan beat the exact progressive calculation by 11.74×. A measured slow transfer path or a much cheaper selective execution would change that comparison.
