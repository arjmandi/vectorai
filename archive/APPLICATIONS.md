# Ten applications of a book you can query at different resolutions

**The most useful outcome would be control over the cost of understanding a document.** A reader could ask for a fact, expand the explanation and inspect the evidence, all from one encoding. A short answer could still recover a tiny detail that changes everything.

These are design hypotheses. I ranked them by value to a reader, how often the work could be reused and how many new capabilities they require beyond the [book experiment](bookfield/README.md). The ranking assumes an ideal implementation of the [proposed design](resources/book-field-design.png). It is a research judgment, with no market forecasts implied.

## Research priorities

**Semantic zoom**, **drastically cheaper repeated inference** and **adaptive computation** are the three goals against which to judge every application below. A reader should be able to change detail without losing the point, reuse a document across many distinct questions and spend extra effort where uncertainty warrants it. The [third study](zoom/README.md) evaluates each goal against direct alternatives. The original ranking below records the motivation for the work.

## What an ideal design would do

The writer processes a document once. It stores a compact set of equation coefficients, the relations they represent, progressively finer corrections and an optional reversible record for exact quotations. A question conditions the equation. A second model predicts the relevant parts of its gradient field. A solver refines the read, and a decoder returns an answer with evidence. The reader can operate after the original book embeddings and attention matrices have been removed.

Three decisions must remain independent.

| Decision | Example |
|---|---|
| Which meaning must survive? | Preserve who summoned a witness and who testified. |
| How accurately must the equation be solved? | Refine the computation until the ranking is stable enough for the request. |
| How much should the reader see? | Give a name, an explanation or a quotation. |

Consider the trial in *Alice’s Adventures in Wonderland*. An overview might simply say that Alice attends a trial. Asked who the first witness was, even the shortest answer must say **the Hatter**. A fuller explanation adds that the White Rabbit called him. A request to verify it should open passage 408 and recover the original words. One [recorded summary](bookfield/results/narrative.csv) assigned the role to the Rabbit. That error illustrates why the smallest detail needed depends on the question.

## Ranked opportunities

| Rank | Gain | Application | What would demonstrate value |
|---|---|---|---|
| 1 | **Control the level of explanation** | A textbook reader expands one idea from a sentence to a worked derivation and its source. Other chapters stay condensed. | At equal word budgets, readers answer more questions correctly and encounter fewer contradictions between levels. |
| 2 | **Pay once to interpret a frequently read document** | A support team serves thousands of different questions about the same product manual. Each request uses the stored coefficients and a new question. | Lower total cost per supported answer after charging for encoding, revisions and every read. |
| 3 | **Spend computation where it can change an answer** | A help system resolves easy queries quickly and refines a rule and its exceptions only when the initial answer is ambiguous. | Fewer field evaluations and lower latency at the same accuracy, including rare exceptions. |
| 4 | **Follow relationships across distant passages** | A research reader links a claim in the abstract, a qualification in the methods and an exception in the appendix. | Recover all necessary passages and their correct roles on unseen questions that require multiple pieces of evidence. |
| 5 | **Reduce the working memory required for long contexts** | A local assistant can keep several manuals available within a device’s memory limit using compact approximations of their attention responses. | More usable documents at fixed peak memory and answer quality, including the shared reader and any exact text. |
| 6 | **Verify a summary at the point of doubt** | An editor expands a claim into its source passage and checks the name, date, qualifier or quotation. | Higher claim support and exact quotation rates, with the reversible storage cost included. |
| 7 | **Deliver useful content progressively** | On a slow connection, a reader receives a compact overview first, then downloads detail for one selected section. | Less data and time to the first correct answer than a compressed document with a searchable index. Count the initial model download separately. |
| 8 | **Detect changes in meaning across versions** | A documentation team asks which answers changed between two releases. A one-word reversal should stand out even if several pages were also rephrased. | Catch more substantive changes with fewer false alarms on harmless rewrites. Track the old and new evidence. |
| 9 | **Give an AI assistant durable project memory** | A project assistant remembers decisions, who made them and which were superseded. It can answer both “what is current?” and “why did we change it?” | Accurate answers after corrections and deletions at a lower update cost than rebuilding or replaying the history. |
| 10 | **Compare a library without rereading every volume** | A literature review finds broad agreement first and expands individual disagreements, tracing each conclusion to the relevant work. | Find minority views and conflicting evidence at a fixed computation budget as the collection grows. |

The first three form a single product. The later applications require additional design work. Long-range reasoning needs a way for distant facts to interact. Quotations need preserved wording. Updates need versioned provenance. A library needs compatible representations and a way to reconcile identities across sources.

## Where the differential equation could earn its cost

An ordinary index can already retrieve text. The distinctive opportunity is to let a solver decide **how much computation is enough for this query**. Suppose the first three passages will be shown. If every computed score is within an error bound of 0.01 and the gap between third and fourth is 0.05, their order across that boundary cannot reverse. The worst change in their difference is 0.02. With a gap of 0.005, the same computation leaves the choice unresolved.

The [pilot derives a bound](bookfield/THEORY.md) for its nonlinear equation. Such a bound certifies agreement with that equation’s ranking. A separate evidence check must establish that the passages support the answer. Selective refinement would also need bounds on omitted regions and the effect of stored approximations. A grid with more points by itself supplies neither.

The strongest comparisons would include [retrieval with a language reader](https://arxiv.org/abs/2005.11401), [RAPTOR’s hierarchy of summaries](https://arxiv.org/abs/2401.18059), [GraphRAG’s graph of entities and communities](https://arxiv.org/abs/2404.16130), [learned context slots](https://arxiv.org/abs/2307.06945) and [key-value cache merging](https://arxiv.org/abs/2503.01330). The essential control is a direct reader given exactly the same stored information as the field.

## How large could the gain be?

For an illustrative workload, suppose an equally accurate direct reader costs 100 units per request. The proposed system spends 10,000 additional units upfront, 10 on each first pass and 50 more on the 20% of reads that need refinement. Its average read cost is 20. It breaks even at 125 requests. At 1,000 requests it costs 30,000 units against 100,000, a 70% saving. If every read needs refinement, the saving at 1,000 requests falls to 30%. These numbers illustrate the economics and are **not a forecast**. If the best direct alternative costs 20 or less per read, even the favorable case never recovers the extra setup cost.

The [actual timings](bookfield/results/end_to_end.csv) illustrate that risk. On batches of 256 supplied query vectors, the fitted learned field took 10.4–10.5 ms. Optimized direct attention over the same fitted groups took 0.87–0.89 ms. Both improved on the original 53–72 ms operation. These timings cover one virtual layer and exclude question encoding and prose generation. The [34.8× and 46.7× storage reductions](bookfield/results/all_results.csv) refer to its key and value arrays. Neither number measures the compression of a book or the cost of a complete answer.

## The first product I would test

Build a reader for a frequently revised software manual. Start with **“Does this setting apply to imported projects?”** Ask for a one-line answer, the rule with its exceptions, and the precise passage for a specified version. Create paired, previously unseen editions where a single word changes the answer. Also include editions with extensive rewording and identical meaning.

Compare a direct index, a summary tree, the same coefficients evaluated directly and the adaptive field. Give them the same final language model, evidence budget and access to exact wording. Remove the source activations after encoding. Measure supported answers, missed exceptions, correct abstentions, quotation accuracy, first-response latency, storage and total cost over repeated use. Include the cost of changing editions.

My proposed success criterion is at least **2× lower total cost** at the expected number of reads per edition, with no reduction in supported-answer rate or recall of answer-changing exceptions compared with the best qualifying baseline. Report uncertainty across manuals. A positive result for the compact representation and a negative result for the solver are both useful outcomes. They identify which part of the design deserves further investment.
