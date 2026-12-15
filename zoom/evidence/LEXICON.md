# Let each book teach its own term vectors

**A book-specific dictionary made the warm 32-passage search competitive.** It avoided running a contextual question encoder altogether. At eight passages it missed the quality requirement. One new library with 1,953 requests still cost **more** from start to finish than the cheapest previous qualifying reader.

[Question](../LEXICON.md) · [Solver settings](../LEXICON-FIT.md) · [Scoring rules](../LEXICON-READER.md) · [Live contract](../LEXICON-LIVE.md) · [Proofs §§178–179](../THEORY.md#178-a-book-can-supply-its-own-term-dictionary) · [Reproduction AJ](../REPRODUCE.md)

## 1. What the differential equation stores

The writer knows a book's paragraphs and the words they contain. It uses a frozen encoder to give each paragraph a target vector. A row of $A$ describes the stem counts in one paragraph. Each row of $H$ will describe one term. With centered paragraph targets $Y$, train the term table by $\dot H=A^\top(Y-AH)-H$. The unique stationary solution minimizes prediction error plus a squared size penalty. It can also be found by a direct linear solver.

A question selects a few rows of the stored $H$ by its word weights. Their normalized sum probes the passage vectors. Two optional filters attenuate prominent modes of the passage space at times 16 and 256. The reader also retains ordinary lexical features and static SSE question and passage vectors. No question from the new book is needed to compile its table. The price includes both $H$ and the original document representations. A compressed representation of a question response still needs a source of exact quotations.

We applied the training and selection procedure to 16 earlier and eight development novels. The chosen policy then searched the 20-book library without receiving the title. All 1,953 requests incurred cost. The 1,861 requests in 19 books with unique source mappings define the primary evidence score. The panel was used in earlier experiments. Treat these comparisons as exploratory.

## 2. Source recovery and the marginal cost of a new question

| Method | Complete at 8 | Complete at 32 | Mean coverage at 32 | Warm seconds | With preparation |
|---|---:|---:|---:|---:|---:|
| Original static | 29.88% | 42.18% | 68.73% | 4.93 | 29.77 |
| Static with two filters | 29.82% | 43.10% | 69.43% | 6.40 | 33.57 |
| Static learned table and filters | 29.66% | 43.20% | 69.29% | 8.80 | 94.33 |
| Contextual table, one iteration | 29.88% | 41.64% | 68.54% | 5.35 | 1,040.17 |
| Contextual table, eight iterations | 30.25% | 42.77% | 69.41% | 6.27 | 1,050.94 |
| Contextual table, 32 iterations | 30.68% | 43.63% | 70.05% | 5.36 | 1,079.02 |
| **Selected table and two filters** | **30.63%** | **43.95%** | **70.28%** | **7.30** | **1,082.17** |
| One contextual encoding reused | 32.13% | 44.06% | 71.00% | 16.16 | 1,046.54 |
| Two contextual encodings | 32.46% | 44.06% | 70.85% | 28.39 | 1,058.78 |

Each entry uses fast arithmetic in the same CPU trial. The controls from [the preceding study](ADAPTER.md) were run afresh. We quote timings for the 1,953 requests together, including selection and source output. The same two filters added 0.32 points [−0.46, +1.17] over the unfiltered 32-iteration table at 32. This gain is inconclusive. The static-only alternative can be an attractive lower-cost option if it meets the user's quality target.

Compared with the original static tree, the selected method gained **0.75 points [0.10, 1.55]** at eight and **1.77 [0.82, 2.84]** at 32. A single plain contextual question reused for both roles was still better at eight by 1.50 [0.44, 2.56]. At 32 the selected table trailed it by 0.11 points [−1.05, +1.22 for the advantage of reuse]. A narrow point gap does not prove equivalence. With a fixed 1,024-word display the selected method recovered every required passage 31.27% of the time versus 30.31% static and 32.40% with reuse. For a progressive 1,024-word display the figures were 31.33%, 30.41% and 31.86%. Masking names dropped the selected 32-passage result to 17.57%.

The full study includes more ablations. Putting the table into an unchanged contextual reader gave 43.85% at 32, while retaining all three stages simultaneously gave 43.31%. The main ablations retrain the ranker for each representation. A comparison between them cannot isolate the differential equation from the learned model.

[Evidence and lengths](../results/lexicon_test_quality.csv) · [Paired title intervals](../results/lexicon_test_diff.csv) · [Name removal](../results/lexicon_test_masked_quality.csv) · [Full timing](../results/lexicon_live_test.csv)

## 3. When would the dictionary pay for itself?

It was **2.21× [1.85, 2.62]** faster than single encoding and **3.89× [3.36, 4.48]** faster than double encoding on warm requests. Five thousand paired block draws measure variation conditional on this machine and workload. Preparation and the observed requests together gave **0.967× [0.965, 0.969]** against single encoding. The 140.74 MB of extra per-book assets across the collection include 117.15 MB of term maps. The additional solve and incidence construction cost 43.04 s. The overall indexed size estimate was 725.24 MB. It excludes shared model weights.

The estimated crossover versus single encoding is $(1074.867-1030.384)\,1953/(16.157-7.303)$, about **9,812 questions**. This assumes unchanged throughput and question distribution. It is an extrapolation from 1,953 different requests. At 10,000 the estimated costs are nearly equal. Even if the added preparation were free, 7.30 seconds still exceeds 5.36 for the unfiltered contextual dictionary. The latter clears the one-point criterion at 32 against the fast two-encoding model on complete recovery and coverage, but its coverage misses against the original count policy. The cheaper static methods also miss the full contract. The original one-point test at **both** depths therefore remains open.

The unaltered dot-product variants matched the offline reference. Faster multiplication changed one ordered list of 32 for the selected method, no admitted set and no displayed output. The SSE table with filters changed one output. Separate model startup, machine load, future distribution shifts and training a new reader can alter the costs.

[Prices and ratios](../results/lexicon_live_test_ratio.csv) · [Address checks](../results/lexicon_live_test_check.csv) · [Book maps](../results/lexicon_bank_test.csv) · [Choice](../output/lexicon/policy.json)

## 4. Does making the field finer help?

For each title, take 128 uniformly spaced rows using the same weights and compare every question for both target spaces. These are **3,906 numerical comparisons** across two representations of 1,953 questions. The reference is the exact linear flow at time 1, evaluated in the eigenbasis. The error column is the mean Frobenius discrepancy divided by the equilibrium norm on each section.

| Forward Euler steps | Relative error | Different top 8 | Different top 32 | Top 32 proved stable by the bound |
|---:|---:|---:|---:|---:|
| 64 | 0.003974 | 27 | 96 | 18 |
| 256 | 0.000990 | 7 | 18 | 772 |
| 1,024 | 0.000247 | 4 | 7 | 2,597 |
| 1,048,576 | 0.000000242 | 0 | 0 | 3,902 |

All certified decisions were correct in the audit. The last row uses the closed form of the Euler recurrence. We did not perform a million separate matrix multiplications. At time 1 the exact solution still disagrees with equilibrium on **2,989** sets of 32. At times 0.125, 4 and 16 the counts are 3,893, 63 and zero. Solver resolution and the function specified by time are separate experimental variables.

On the same small sections, the common conjugate gradient solve at 1, 8 and 32 iterations differed from equilibrium on 3,904, 23 and zero sets of 32. Full books are harder. The median relative BGE dual residual at those steps was 2.558, 0.618 and 0.000486. At step 32 the measured mean relative table error from half precision alone was about 0.000207. The largest full-book residual was still 9.27 in absolute norm. The small-section result cannot certify finished full-book rankings.

[Resolution and certificates](../results/lexicon_field.csv) · [Numerical code](../experiments/lexicon_field.py) · [Testing a cheaper representation of local context](../COINCIDENCE.md)
