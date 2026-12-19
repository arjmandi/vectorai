# Can a denser field rescue the stronger passage reader?

**No, for this fixed reader and retrieval target.** The original nonlinear field returned a supporting paragraph in the first three for **447 of 1,953 questions**. Even with the correct answers in advance, choosing the best uniform grid separately for each question could add **zero** hits. Direct cosine on the very same four-bit paragraph vectors found **1,047**. This is the second passage score we can now stop refining.

[Decision review](../../REVIEW.md) · [Earlier two novels](../../bookfield/ATTRIBUTION-RESULTS.md) · [Predeclared transfer](../BOOK-ROOTS.md) · [Grid proof](../BOOK-ROOTS-GRIDS.md) · [Comparison contract](../BOOK-ROOTS-GRADE.md) · [Direct method](../BOOK-ROOTS-DIRECT.md) · [Independent check](../BOOK-ROOTS-CHECK.md)

## Which part of the original idea was tested?

We had two very different ways to represent a passage. The [four-book bound](GRID-LIMIT.md) concerned a compact global attention response. Its poor result did not settle the case of the stronger **local** reader. The latter found 33 of 72 supports in the pilot compared with only four using the attention response. It has its own equation, graph and storage. It is the subject of this experiment.

Give the reader the correct novel, a question and a fixed record. The original MiniLM encoder supplies one feature vector per question. For each paragraph it supplies an average of final hidden vectors including special tokens, with pieces of up to 96 content tokens, normalized after averaging. Long paragraphs stay at one address. After a fixed rotation and four-bit quantization we retain a link to the paragraph itself, the two neighbors and the most similar other paragraph. Repeat self for a missing neighbor. The benchmark has no authoritative chapter labels. We used one sequence per title, the natural order of the released paragraphs and no inferred chapter breaks.

Let $s_j$ be the cosine of the question with address $j$ and let $b_j$ be its standardized value multiplied by 0.65 and clipped to $[-2.5,2.5]$. With the four neighbors denoted by $e(i,a)$, use the [original equation](../../bookfield/src/field.py)

$$
T_i(x)=\sum_{a=1}^4 w_a\tanh(b_{e(i,a)}+0.45x),\qquad \dot x=T_i(x)-x,\qquad x(0)=0
$$

with weights 0.7, 0.1, 0.1, 0.1. The unique equilibrium is the intended score. It is a scalar gradient flow with potential $x^2/2-\sum_a (w_a/0.45)\log\cosh(b_{e(i,a)}+0.45x)$. The curvature is at least 0.55. A **second**, frozen diffusion model trained on random equations draws the coefficients of a degree-eight velocity approximation for each paragraph, given its four biases. Use the original four denoising steps and seed, 33 uniformly spaced nodes and 16 clipped unit Euler steps. A larger state grid here increases the precision of velocity interpolation on one equation per paragraph. It does not add more paragraph vectors.

## How large was the effect?

The primary comparison retains the earlier 1,861 eligible questions over 19 novels. Count a hit when one annotated paragraph appears among the first three. For the second target require every source among the first eight. Rates weight each title equally. Counts pool questions. For example, 424/1,861 is 22.78% by question, or 23.41% by title.

| Ranking | Any in three | By title | All in eight | By title |
|---|---:|---:|---:|---:|
| Unpacked MiniLM cosine | 1,000 | 53.80% | 378 | 21.29% |
| Same vectors after four-bit packing | **1,000** | **53.91%** | **375** | **21.09%** |
| Weighted clipped similarities | 763 | 41.11% | 302 | 17.29% |
| One nonlinear update | 434 | 23.91% | 148 | 8.61% |
| Known equation at equilibrium | 420 | 23.14% | 132 | 7.75% |
| Generated field, original 33 nodes | 424 | 23.41% | 132 | 7.74% |
| BM25 on the same book | 1,201 | 64.20% | 452 | 25.25% |
| Earlier trained reranker with a separate 32-candidate pipeline | 1,715 | 92.17% | 721 | 40.27% |

[Counts, word exposure and all alternatives](../results/book_roots_coverage.csv) · [Title-level outcomes](../results/book_roots_books.csv) · [10,000 paired title resamples](../results/book_roots_paired.csv)

The generated result trailed packed cosine by **30.50 points [26.46, 34.51]** on the first target and **13.36 [10.66, 16.16]** on the second. It failed the [pilot targets](../../bookfield/PROTOCOL.md) of 80% any-support retrieval and being within five points of the unpacked reader. Its numerical behavior passed the separate targets of mean error below 0.01 and top-three accuracy within two points of the known equation.

* On all 1,953 requests over 20 editions, including the unresolved marks, the generated reader trailed packed cosine by 30.43 title points [26.53, 34.16]. It recovered all sources among eight for 138 questions versus 389. The [same four novels](RESPONSE-AUDIT.md) as the earlier attention audit yielded 109 versus 223 hits in three. The encoder representation here differs from the one that found 231 in that study.
* On the original 480 four-source requests, the generated ranking found at least one source for 132 versus 260 by packed cosine. Neither completed all sources in eight. Both also completed zero of all 509 four-source questions. This is a different budget from the earlier 4,096-word study.
* The comparator with 1,715 hits uses other retrieval signals and training. It measures the gap to a practical reader. Packed cosine isolates what the equation adds to the same stored information.

## Why did the ranking fail?

Here we change one operation at a time, keeping all marked paragraphs and the same 1,861 questions. Gains and losses count questions. The intervals are marginal 95% paired title intervals. The described chain is one order of operations. Interactions mean the losses cannot be assigned uniquely to individual features.

| Intervention in sequence | Hits afterwards | Gained | Lost | Change by title, points |
|---|---:|---:|---:|---:|
| Quantize the paragraph vectors | 1,000 | 17 | 17 | +0.12 [−0.57, +0.76] |
| Mix in the three other addresses, before clipping | 934 | 92 | 158 | −3.40 [−5.27, −1.46] |
| Cap the four standardized similarities before mixing | 763 | 21 | 192 | **−9.40 [−13.30, −5.77]** |
| Apply tanh to each score before mixing | 434 | 50 | 379 | **−17.20 [−20.96, −13.14]** |
| Iterate to the equilibrium | 420 | 2 | 16 | −0.77 [−1.14, −0.43] |
| Substitute the generated 33-node reader | 424 | 4 | 0 | +0.27 [+0.05, +0.57] |

[Every contrast, including simultaneous intervals](../results/book_roots_steps.csv) · [All resulting rankings](../results/book_roots_transforms.csv) · [Clipping by title](../results/book_roots_shifts.csv)

Both large losses remain below zero after simultaneous adjustment across all 19 contrasts and both outcomes. The generator's small improvement does not. Clipping alone destroys order among highly similar passages. **637 of 1,953 questions** have at least four addresses above the positive limit. Even without clipping, applying tanh before averaging the four values lowered the title mean from 50.51% to 25.84%. A strictly increasing transform applied after computing one final score would preserve its ranking. Applying it to individual terms *before* taking their weighted sum need not. This interaction matters because a very strong self match is then worth little more than a moderately strong one.

**Are there useful exceptions?** There were 115 questions on which the generator succeeded and packed cosine failed. Conversely, 691 went the other way. A [post hoc complement check](../results/book_roots_overlap.csv) found only **three** of the 115 missed by all three of packed cosine, weighted similarity and one update. There were **two** missed by the expanded set of ten noniterative calculations. No generated top-three hit was unique against the menu including earlier independent retrieval and reranking. These are optimistic limits on selecting one ranking with the answers available. A new combination of signals or a ranking of passages from a union can behave differently.

## Would any level of resolution help?

**Field grid.** At the pilot's 33 nodes the generated score's mean absolute deviation from the 24-update reference was 0.000366 over 9,212,068 question–address pairs. Its largest discrepancy was 0.003683. At 65,537 nodes the mean deviation was 0.000345. Between 33 and 65,537 nodes **zero top-three sets changed**. The highest probe describes 603,731,300,516 logical nodal values. It needed 294,786,176 actual evaluations of adjacent nodes, two at each of 16 updates per pair. No dense array of 604 billion values was built.

| Over all 1,953 requests, same learned coefficients | Question–paragraph pairs possible in three | Maximum questions with at least one source |
|---|---:|---:|
| Original 33-node outputs | 5,859 | 447 |
| Any integer grid size ≥2, high precision | 5,907 | **447** |
| Allow up to 0.00001 error per state update | At most 5,923 | **447** |
| Ordinary cosine, no field | 5,859 | **1,047** |

The [all-grid proof](../BOOK-ROOTS-GRIDS.md) brackets every trajectory using curvature, step error and the actual coefficients of each polynomial. Compare upper endpoints against the third largest lower endpoint. Once a passage is out of contention for every finer grid there is no need to evaluate it again. The high-precision sweep performed 694,158 individual grid solves for shortlisted addresses and left **no unresolved membership**. It witnessed 48 extra addresses on 48 questions. Under the wider numerical allowance 40 memberships were unresolved, so we kept them all in the optimistic count. The stored 33-node calculation falls inside this check on membership. The allowance for a general implementation is conditional on its per-step errors. For every question the oracle lower and upper **success flags** agreed with the 33-node flag. The changing addresses never turned a miss into a hit. This statement concerns any one marked paragraph among three, this equation, model, draw, graph, integration schedule and ranking. It says nothing about untested readers or all sources in eight. In fact, the two-node probe completed 137 primary questions in eight versus 132 at the finest probe.

[Probe work](../results/book_roots_probes.csv) · [Uniform enclosures](../results/book_roots_bounds.csv) · [Membership](../results/book_roots_witnesses.csv) · [Success bounds](../results/book_roots_oracle.csv) · [Changed outcomes](../results/book_roots_movement.csv)

**Source resolution.** Returning just one predefined representative per group of 64, 16, four or one consecutive paragraphs raised top-three hits from 103 to 127 to 228 to 424 as more addresses became available. Direct cosine gave 108, 165, 336 and 1,000. Finer *storage* is useful. Placing the generated conditioning at the wrong paragraph reduced 424 to 176. A single denoising step achieved 427 and direct regression 420. The field responds to its inputs, but four denoising steps have no demonstrated advantage here.

**Display budget.** Apply the earlier nested word placement without changing priorities or truncating a source to count a success. The endpoint is completion of **every** marked paragraph, a stricter task than returning any supporting sentence. Title-weighted results follow.

| Words | Generated | Packed cosine | Best direct at this budget | Generated minus best, paired 95% |
|---|---:|---:|---:|---:|
| 48 | 7, 0.34% | 53, 2.82% | 4.90% | −4.56 [−5.70, −3.45] |
| 112 | 19, 0.95% | 105, 5.67% | 9.86% | −8.90 [−10.73, −7.36] |
| 224 | 41, 2.20% | 190, 10.45% | 20.30% | −18.11 [−20.90, −15.41] |
| 4,096, separate schedule | 18.85% | 35.75% | 54.51% | −35.66 [−39.53, −32.46] |

The short-level mean trailed packed cosine by 5.15 points [3.96, 6.38] and the strongest of 326 direct choices reselected per width by 10.52 [8.89, 12.28]. The 326 comprise four direct controls and 322 prior non-field schedules. Including all 386 earlier schedules gave the same three short-level winners. The earlier linked reader's 54.27% is a separate ranking at 4,096 words. The stronger alternative with extra review reached 55.25% under its own costs. [Earlier comparison](NOVEL-CONTROLS.md). The present comparison measures source completion. It does not evaluate a natural-language answer, an exact token decoder or a cheaper operating service.

## The solver has an even cheaper direct competitor

**There is a positive mathematical result here.** Since $T_i(x)-x$ is strictly decreasing, $z_i\ge t$ exactly when $T_i(t)\ge t$ for the equilibrium $z_i$. At a shared threshold the same transformed address contributes to all four kinds of edge. A single transform at $t=1$ gives an upper bound and, by contraction, a lower bound. Keep every address whose upper limit could beat the relevant cutoff, then solve only those equations. This is [a reduction for the exact equation](../THEORY.md#1062-can-we-verify-the-top-passages-without-solving-every-equilibrium). It does not assume the separately generated velocity shares the same roots.

| Requested set | Candidates left to solve, of 9,212,068 | Same returned order as converged reference | Verified sets |
|---|---:|---:|---:|
| First three | 6,674 | 1,953/1,953 | 1,953/1,953 |
| First 32 | 76,978 | 1,953/1,953 | 1,953/1,953 |

The [independent membership check](../BOOK-ROOTS-CHECK.md) uses only the proposed addresses, the fixed clipped biases and signs at two thresholds around one candidate's proposed root. There were five ties at the three-passage boundary. The tied equations have the same self bias and identical multisets of neighbor biases. The address order was correct. All strict inequalities had more than 85 times the demanded numerical slack. A single shift without refining any survivors also achieved 420 primary hits although four top-three sets differed from equilibrium.

[Work by book](../results/book_roots_screen.csv) · [Independent certificate](../results/book_roots_certified.csv) · [Clock for filtering and refinement](../results/book_roots_direct_times.csv) · [Clock for verification](../results/book_roots_certified_times.csv)

The one-thread diagnostic took 0.402 s for filtering and 0.068 s for refinement to return the first three across all books. Independent verification cost another 0.777 s. Computing all roots in the same comparison took 14.365 s before ranking. That full calculation performs 51 updates plus a residual check on every candidate. The earlier 24-update float32 operation took 2.77 s. The actual generated operator spent 14.43 s producing coefficients and 2.91 s using its grid, **17.34 s** in total. These are isolated calculations from prepared biases under concurrent load. Retrieving the easier direct cosine score including bias assembly took 0.175 s and was more accurate. Ranking and generating both sequences of word displays took a further 1.82 s for cosine or 1.84 s for the generated score. These unequal calculations cannot be quoted as costs of answering 10,000 fresh requests.

## Inputs, verification and evidence boundary

* The writer used 6,266,923 content WordPieces, 124,313 pieces of text and 92,372 paragraph addresses. Document encoding took 797.46 s and question encoding 5.95 s under load. At one paragraph per cell, stored coefficients, links and metadata cost 20,506,584 bytes plus 369,488 for word counts. All four scales together took 27,609,998 bytes. Unpacked paragraph vectors took 141,883,392. The packed cosine comparator can skip the links entirely. Source words for display and shared [encoder weights](../results/book_roots_encoder.csv) are extra. [Storage](../results/book_roots_write.csv) · [Preparation](../results/book_roots_write_time.csv) · [Stage clocks](../results/book_roots_stages.csv).
* Rebuilding the original writer reproduced every record. An additional traversal using a different matrix multiplication exposed a [tie in book 33](../results/book_roots_tie.csv) in a 64-paragraph group. Both links had integer dot product 2,127 and squared target norm 2,314. Their order reversed in float32. Keeping the original link was the primary decision. Changing it altered 27 sets summed over methods, widths and comparisons but **no hit counts** in the [sensitivity check](../results/book_roots_tie_effects.csv). The paragraph-level result is independent of it.
* The compact reader is denied access to source vectors and annotations. The writer, raw comparator and grader run separately. All score hashes, threshold sets and display outcomes were checked before the [paired report was replayed](../REPRODUCE.md#rl-does-nonlinear-passage-retrieval-need-a-generated-field). This is an exploratory transfer on already studied books. Repeated selection over the full research history is outside the intervals.
