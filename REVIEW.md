# Is VectorAI still testing its original idea?

**Decision review · updated 19 December 2026**

[Illustrated decision brief](zoom/output/pdf/Vectorai-Review.pdf) · [What we set out to build](resources/book-field-design.png) · [Decision criteria](zoom/GOALS-UPDATE.md) · [Recomputed comparisons](zoom/evidence/LINEAGE.md) · [Results and limitations](zoom/LATEST.md)

## My judgment

**Retire both original passage scores and the current way of choosing answers from attention mass. Give the evidence reader its own goals. Pause expansion into new applications.** The generator works numerically. On [20 novels](zoom/evidence/BOOK-ROOTS.md) it located support in the top three for 447 of 1,953 questions. Direct similarity using the same stored vectors found 1,047. Even choosing a perfect grid for each question could add zero hits. On [1,107 matched edits](zoom/evidence/SCOPE-PAIR.md) where answers had to change, none of 35 compact readings at either tested strength got more than two pairs right. This leaves a narrow question about how to store and read the distinction that matters. The stronger practical result is a way to find and present separated sources. **Zero of the three full application tests has passed.**

The project now answers two different questions.

* **Can the equation preserve a distinction the reader cares about, and can a second model recover it more efficiently at different resolutions?** We built this pipeline in miniature. It works numerically. Its direct competitor reads the same stored information faster and more accurately in the original comparison.
* **Can a system find evidence, show the right amount and decide when to read more?** We have real gains here. Many survive replacing the differential equation with a simpler calculation or never used the proposed solver. They merit their own benchmark.

I let the second question absorb most of the later work. The three goals remained relevant, but progress on their components became a substitute for checking whether the original mechanism caused that progress. That is the drift.

## The most revealing test

Imagine asking a book which character did something. First save an approximation to how one set of attention heads responds. Now hold that memory fixed and change only how we read it.

| Per book | Alice | The Wizard of Oz |
|---|---:|---:|
| Original keys and values of one virtual layer | 55.63 MB | 74.57 MB |
| Same stored coefficients for both compact readers | 1.60 MB | 1.60 MB |
| Error over the novel, generated field | 2.89% | 2.38% |
| Error over the novel, direct calculation | **2.46%** | **2.04%** |
| CPU time, 256 prepared query rows, generated field | 10.50 ms | 10.40 ms |
| Same inputs, direct optimized calculation | **0.885 ms** | **0.870 ms** |

[Original study](bookfield/README.md) · [Timer](bookfield/experiments/end_to_end.py) · [Every batch size](zoom/results/lineage_solver.csv)

**The smaller record was real. The second model did not produce that reduction.** Fitting the keys and values did. Even with the learned solver's lookup table ready, the direct calculation was about twelve times faster at that batch size. A simpler direct NumPy implementation was also faster. The ratio measures one operation on supplied projections. It says nothing about total book size, question encoding or answering speed.

Then ask whether the recovered response contains the right evidence. Using averaged responses to rank passages, the original uncompressed attention and the compressed field each found a marked passage in the first three for only **4 of 72** questions. In a separate [four-book test](zoom/evidence/BEARINGS.md), exact attention mass located a marked paragraph in the first three for **8 of 406** questions. Another comparison using the same value projection found **322**, and a trained reranker found **368**. A perfect solver for the first scoring rule would still return its poor ranking. The first research question is what the equation should represent.

### What happened when we changed only the solver?

I [replayed the original two novels](bookfield/ATTRIBUTION-RESULTS.md). Three different experiments had been easy to read as one pipeline. The global attention approximation, the local passage score and the word decoder actually start from different stored information.

* **Which animals replace the croquet balls in *Alice*?** The answer is hedgehogs. The [correct passage](bookfield/results/attribution_croquet.csv) ranked second by direct weighting, fifth after one nonlinear update and ninth at equilibrium. The generated grid also ranked it ninth. Across all 72 questions the direct rule found a marked passage 43 times, one update 35 times, exact solution 33 and generation 33. At 33 nodes the generated and exact equations selected identical top-three sets on **all 72**. The principal problem here is what the equation rewards.
* **Does resolution buy information?** On fixed four-bit addresses, the virtual attention reader rose from zero hits at two nodes to three at nine. It stayed at three at 65,537 nodes. Evaluating the same coefficients directly got four. In the separate word reader, going from 33 to 65,537 changed **two of 84,765** words. Both were right before refinement. In *Oz*, “give” became “take”. [The score margins](bookfield/results/attribution_boundary.csv) were tiny. These are counterexamples to guaranteed improvement.
* **Did training on fields help?** With the solver bypassed, field training initially appeared to recover 3,003 more tokens. In exact arithmetic a ridge matrix must have every eigenvalue at least as large as its positive penalty. All three [single-precision training matrices](bookfield/results/attribution_rayleigh.csv) violated that lower bound. After fitting the same objective in higher precision, field training **lost 128** tokens. A [diagnostic change to the decoder offset](bookfield/results/attribution_precision.csv) reached about 93.3% with all three training signals. Just 22 of 1,063 passages were entirely intact in each case.

Restoring words presents its own cost. The two three-bit contextual records occupy 12.21 MB. Compressed normalized token IDs and boundaries occupy **0.13 MB** with exact recovery. These records support different operations. We have no case for replacing a word archive with the tested field memory.

**One apparent success was built into the test.** In the [role reversal task](bookfield/ATTRIBUTION-ROLES-RESULTS.md), each pair named only two people. A reader given an unordered set of names could answer all 256 questions by returning the person absent from the question. Choosing the supporting sentence was harder. The projected reader chose 195 correctly. Weighting, exact equilibrium and field generation kept all 256 of its choices, including the 61 mistakes. For this two-sentence graph we can prove the equation must preserve the initial order. Explicit sender matching raised the result to 256, and direct sender lookup did the same. A useful test should change the record under the **same question** and require a correct source.

### Did it improve on longer books?

[Transferring the original reader](zoom/evidence/RESPONSE-AUDIT.md) to four longer novels exposed the largest gap. We gave the reader the right book and asked it to find a marked paragraph in the first three. We tested four existing attention records, two ways to write the passage addresses and 23 ways to compute the response. Both runs reproduced all rankings.

| Matched passage test on 406 questions | Correct |
|---|---:|
| Full uncompressed attention, four-bit addresses | **4** |
| Best single compact response ranking of 184, four-bit addresses | **7** |
| Allow perfect selection per question among those 184 with the answer key | **14** |
| Best response with unrounded passage vectors | **12** |
| Simple mean of hidden states, same four-bit address precision | **231** |
| BM25, a lexical control | **285** |
| Earlier trained reranker with a separate retrieval index | **368** |

The best packed response trailed the simpler packed control by 55.17 percentage points [50.00, 59.61]. Moving from 33 to 65,537 generated nodes changed 51 top-three sets across four writers. It gained **no** additional successes and lost none. At 48, 112 and 224 words the best packed response returned all marked paragraphs for **0, 0 and 1** question versus **23, 48 and 92** with the best archived direct reader at each allowance. Paragraphs can cost different numbers of words. These tests complement each other.

**Could a much larger field rescue it?** [For this reader we can now rule that out](zoom/evidence/GRID-LIMIT.md). With one stored record and the learned field, even choosing the best resolution for each question with the answer key can recover only **12 of 406**. Allowing a different record, address calculation and velocity for each question raises the limit to **16**, against 231 for the simple average. We evaluated every uniform grid from 2 to 256 points. A [bound on interpolation and solver error](zoom/GRID-LIMIT-BOUND.md) covers every finer uniform grid within explicit tolerances. It keeps the coefficients, time steps, stored vectors and passage score fixed. We checked 170 million individual scores against that bound. The best single result used seven points and the known velocity.

This [bound on adaptive selection](zoom/THEORY.md#1056-the-maximum-a-choice-among-saved-readers-can-achieve) is just the union of successes. Even a reader told which ranking would work cannot recover evidence missing from all of them. Combining multiple rankings or changing what they score is a different question. The packed response also needed 1.74 MB of paragraph addresses in addition to the 1.60 MB of fitted coefficients across those four titles. **Stop optimizing this passage score.** We can now isolate what compression contributed.

### Would restoring every key and value rescue it?

[No, for the score we used.](zoom/evidence/RESPONSE-FULL.md) We restored the original keys and values both when writing each paragraph address and when reading a question. The exact virtual attention operation found support for **4 of 406**, all four also found by the hidden-state average. The average found **227 more**, a difference of 55.91 points [50.99, 60.59]. With unrounded passage vectors the comparison became 10 against 232. Removing the mean vector of the book before ranking gave 7 against 212. Neither compressing the memory nor rounding the addresses accounts for most of the gap.

Why could a small numerical error have been so misleading? **97.81% of paragraph energy belonged to the average vector of the book** in the exact attention calculation. Repeating that average for every paragraph would preserve this part while giving every paragraph the same score. For the hidden-state control the fraction was 21.99%. [The calculation](zoom/results/response_full_pooled.csv) explains a weakness in our error measure. It cannot by itself explain the ranking failure, since removing the shared mean did little to rescue the score.

The four books took **826.87 MB** for original coefficients and packed addresses or **3.34 MB** in compact form. That is a genuine 248-fold reduction in that part of memory. The simpler reader used only the **1.74 MB** of addresses. All three still need the same shared encoder and a way to recover the source words. The missing result is a useful answer that justifies storing the extra coefficients.

### What about the stronger nonlinear equation?

The pilot's other passage score deserved a separate test. Its inputs are four similarities. They describe the paragraph itself, its two neighbors and a related paragraph. A diffusion model draws one velocity for each candidate. We [ran the original model and its controls on all 20 novels](zoom/evidence/BOOK-ROOTS.md), rebuilding 92,372 paragraph addresses and testing 9,212,068 question–paragraph pairs. The mean score error was 0.000366 against a pilot target of 0.01.

| Operation, in order | Primary questions with a hit in three, of 1,861 | Effect in title-weighted points |
|---|---:|---:|
| Direct cosine, uncompressed | 1,000 | Starting point |
| Pack the addresses into four bits per coordinate | 1,000 | +0.12 |
| Mix in the three other addresses | 934 | −3.40 |
| Clip the four scores before mixing | 763 | **−9.40** |
| Apply tanh to the four terms before averaging | 434 | **−17.20** |
| Iterate to equilibrium | 420 | −0.77 |
| Substitute the generated field | 424 | +0.27 |

Packing preserved the overall count. Most of the loss came from suppressing very strong matches. The model approximated an equation that rewarded the wrong properties. Against direct cosine the gap was **−30.50 points [−34.51, −26.46]**. The generated grid recovered four more answers than exact solution, a small improvement that did not survive adjustment across the full set of comparisons.

On all 1,953 questions including alignment failures, [every possible uniform grid](zoom/results/book_roots_oracle.csv) together could retrieve 447 supports, exactly the same questions as the original grid. At 48, 112 and 224 words the generated reader returned all necessary paragraphs for 7, 19 and 41 of the primary 1,861 requests. The same compact vectors read by cosine returned 53, 105 and 190. Finer *stored passages* helped both. Finer *numerical sampling* cannot rescue this top-three score.

One result worth keeping is a [proof and independent test](zoom/BOOK-ROOTS-CHECK.md) that a threshold on the velocity can screen out passages without solving them. Solving only 6,674 of the 9.21 million candidate equations reproduced all the top-three choices of the exact solver. Five boundary ties were verified with the original address order. This saves calculation inside the equation. It preserves the same ranking errors.

### When an edit changed the answer, did the reader notice?

[We tested the same question on two versions of a book-sized collection](zoom/evidence/SCOPE-PAIR.md). Each edition had 700 passages, about 81,000 words. We swapped the position of the original and the human edit randomly for each passage. The 1,568 paired questions included 1,107 whose answers had to change. Readers saw neither the location of the relevant passage nor the two correct answers.

| How we scored each proposed ending | Answer changed when required | Both versions right, of 1,107 | If given both answers, assigned to the right editions |
|---|---:|---:|---:|
| Full uncompressed log attention mass | 0 | 0 | 48.96% |
| Same score on ordinary compact fit | 1 | 0 | 47.52% |
| Fixed derivative fit, direct | 22 | 2 | 51.40% |
| Identical fit, 33 generated nodes | 19 | 2 | 50.32% |
| Identical fit, 65,537 generated nodes | 19 | 2 | 50.32% |
| Nearest passage by cosine | 65 | 3 | 51.22% |

The final column is a separate, easier test. Neutral guessing earns 49.46% because 12 unsupported labels still count as failures. The 33-node score was +0.86 points [−1.99, +3.72] above that. Even letting an evaluator tune three fixed answer preferences with the labels can raise its **two** correct pairs to at most **19**. These results apply to the existing scalar retrieval score used to choose among three endings. They do not measure a trained language decoder using the value vectors.

**Small reconstruction error can hide a lost distinction.** The exact change between the two editions was only 2.29% of the typical response magnitude. The derivative writer had 8.39% error on responses and **344%** on the difference. Predicting zero change gives 100% on the second measure. The ordinary writer achieved 5.82% and 194%. Both retained some directional information, but exaggerated the change. The 33-node field raised 344% to 346%. The [mathematical reason](zoom/THEORY.md#1070-how-much-does-an-accurate-response-tell-us-about-a-small-change) is that errors in the two responses may cancel or compound.

The compact record took 399,360 bytes per edition for coefficients, about 403 times smaller than the original keys and values. The direct computation took 10.61 seconds for the same prepared inputs the generated table took 17.05 seconds to process. No service speedup follows. **Stop using this mass score as an answer decoder.** The important remaining question concerns the information a reader can recover from the richer vector response.

## Where the original chain held and where it broke

| Part of the sketch | What we actually established | Judgment |
|---|---|---|
| Information → mathematical representation | A useful unit of information is a distinction that changes an answer, such as a swapped agent or negated claim. Attention describes a query-dependent response. A weighted sum can hide identity and order. | Defined. Token identity and meaning require separate tests. |
| Representation → differential equation | A scalar potential and a gradient flow recover a specified attention operation. The two novels use 84,765 normalized tokens and 12 heads over locally encoded blocks. | Proved for that operation. This is a virtual global layer, short of a full-book transformer. |
| Equation → field generated by a second AI | A separate diffusion model learned the velocity coefficients of a restricted family. On 24 cases at 17 nodes its mean root error was 0.000422. Direct regression gave 0.000470, interpolation 0.000138. | Real feasibility demonstration. A language-model prompt and this small family cannot establish general solver quality. |
| Field resolution → meaning | We sampled 2.508 billion velocities per method. The nonlinear ranking still found a marked passage in 33 of 72 cases versus 43 by direct weighting. With 12 passages fixed, all tested grids retained the same 4 of 36 events. | Finer numerical sampling did not create semantic zoom. Explicitly arranging the information in layers helped, and direct indexing matched it. |
| Response → words | The three-bit contextual route recovered 71,765 of 84,765 token positions versus 73,084 directly. Encoding a reversible identity channel recovered all normalized tokens. | Keeping identities or the original source is doing indispensable work in the exact readers we tested. |
| Useful questions → application performance | Linked passages, source addresses, reranking and allocation improve pieces of a reading service. | Substantial engineering progress. Attribution to the entire original chain remains open. |

[Equation and assumptions](bookfield/THEORY.md) · [AI comparison](bookfield/results/field_comparison.csv) · [Grid stress](bookfield/results/stress.csv) · [Word recovery](bookfield/results/full_inversion.csv) · [Fixed output](bookfield/results/summaries.csv)

### Why the distinction matters mathematically

For a query $q$, stored keys $k_i$, values $v_i$ and log weights $b_i$, define

$$
\Phi(q,r)=\log\sum_i \exp\left(b_i+q^\top k_i/\sqrt{32}+r^\top v_i\right).
$$

Differentiating with respect to the auxiliary vector $r$ at zero gives the ordinary attention output. If $d_i$ is the gap between the largest score and score $i$, the equation $\dot z_i=(d_i/8)(1-z_i^2)$ with $z_i(0)=0$ has solution $\tanh(d_it/8)$. Then $[(1-z_i(1))/(1+z_i(1))]^4=\exp(-d_i)$. Normalization gives exactly the same weights as direct softmax. This is an actual [gradient flow](bookfield/THEORY.md#a-euclidean-gradient-that-a-second-model-can-sample). It also explains why solving it more accurately cannot improve the exact attention rule itself.

If two editions yield the same stored record but give opposite answers to the same question, any reader using only that record and question receives identical inputs. Even a randomized generator has the same output distribution on both. For equally likely editions and disjoint correct answers, mean accuracy is at most one half. More samples can reduce numerical error. They cannot resolve this collision without additional information. This conditional argument does **not** establish that the real records collide, or rule out a better encoder.

We changed the meaning of *resolution* several times. A denser mesh refines an existing calculation. A larger stored representation can preserve more distinctions. A longer excerpt changes what the reader sees. More model calls buy additional observations. Only the first directly tests the original claim about drawing the field. The other three need their own controls.

## The three decisions, in priority order

### 1 · Semantic zoom remains the best test of the idea

The strongest practical discovery is that **evidence can live far apart**. At 4,096 words on 1,861 eligible questions across 19 novels, [linked passages](zoom/evidence/SCROLL.md) recovered all marked paragraphs on 54.27% of questions averaged across titles. Even a perfect single window could reach only 33.25%. The gap was +21.02 points [18.09, 24.07]. Keeping the extra edition and unresolved alignments gave 52.87% versus 32.35% on all 1,953 questions. This is a result about the shape of the display. Another system that links passages can exploit the same fact. Four-source questions reached only 12.06% in that comparison.

**A stronger comparison changes the interpretation.** In a [new audit of 386 nested policies](zoom/evidence/NOVEL-CONTROLS.md), a direct alternative using the identical 512 proposals reached **54.51%** with no extra review. Additional reranking reached **55.25%**. The original reader's differences were −0.23 points [−1.82, +1.18] and −0.98 [−2.16, +0.13]. We can credit the linked display with overcoming a spatial limit. We cannot credit the original ranking model with a defensible lead over other readers.

At 48, 112 and 224 words the original averaged 9.95% complete paragraph sets against 11.61% for the best other single policy, −1.67 points [−2.05, −1.32]. Even if the evidence locations were given, [all four paragraphs](zoom/evidence/DAHLIA.md) would fit at 224 words for only 16 of 509 four-source questions, and for none at the two smaller budgets. Every tested policy scored zero on that subset at 224. A useful short answer could cite a smaller passage. This is a reason to score exact supporting phrases and meaning separately while keeping whole-paragraph failures visible.

For the actual short views we have made visible progress over our [first attempt](zoom/evidence/GUTEN.md). The harder question is whether it beats a competent reader today.

| Whole marked phrases out of 1,800, on the same 60 books | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Early continuous windows | 675 | 957 | 1,126 |
| Selected corrected forecasts | 787 | 1,137 | 1,298 |
| Best by width among 28 direct selectors that preserve every earlier position | 787 | 1,152 | 1,302 |
| Best by width among the original 23,338 eligible comparisons | 788 | 1,157 | 1,302 |

[Selected procedure](zoom/evidence/ACACIA-BOOKS.md) · [New paired audit](zoom/evidence/LINEAGE.md) · [Uncertainty by width](zoom/results/lineage_nesting.csv)

The mean deficit against the 28 nested choices was **−0.35 percentage points [−0.96, −0.17]**. Against one fixed direct method across all widths it was −0.24 [−0.72, +0.04]. A word remaining visible does not certify that the answer preserves its meaning. On [2,057 negation groups](zoom/evidence/PALMETTO.md), one trajectory model got 682, 801 and 806 wholly right versus 709, 823 and 835 for the best direct alternatives. We then [read 833,426 combinations of sentences](zoom/evidence/LANTANA.md). Integrating the effect of restoring a sentence tied simple pooling on average, with both below the strongest rivals. At 224 words the scores moved in the right direction for 894 of 1,107 answer reversals. The reader got both sides right only 426 times. Even [perfect tuning of three global answer preferences](zoom/LANTANA-LIMIT.md) can raise that to at most 469. This later gradient describes a reader already shown the passage. It cannot replace that first reading.

**I corrected our comparison with published negation scores.** Our earlier 37.77% counted groups with missing versions. The [original scoring rule](https://aclanthology.org/2022.emnlp-main.598.pdf#page=6) keeps only 1,402 complete groups. [Restoring 3,177 settings](zoom/evidence/CONDA-SPLITS.md) gave the selected gradient reader 401, 475 and 482 complete groups at the three allowances. The strongest local controls reached 442, 530 and 535. Even perfect global calibration of the three answer scores can reach only 427, 503 and 523. At 224 words our gradient reader scored **34.38%**, the selected direct reader 35.38% and the highest control 38.16%. [Few-shot Llama 3.1 70B was reported at 43.3%](https://aclanthology.org/2026.findings-acl.578.pdf#page=6). We verified the public inputs. Prompting, budget and supervision still differ.

A [three-level summary test](zoom/evidence/LADDER.md) on 1,044 scientific papers gave +0.07 ROUGE-L [−0.04, +0.18] against the matched direct comparison. The first level lost. No study satisfies the full combination of meaning, source identity, protected negation and positive paired gains at every width.

**The seven-point lead over a generative model was real, but it barely depended on solving.** On [the same 96 scientific papers](zoom/evidence/PAPER-TRACE.md), one weighted update retained **7.02 of the 7.08** ROUGE-L points over local Qwen3 4B. Solving contributed +0.06 [−0.26, +0.34]. At 112 words the lead over Qwen was +49.40 points on 32 references that reused at least half their wording from the source and −0.93 on the other 64. On a separate similarity measure the mean difference was only +0.32 [−1.05, +1.63]. Both readers matched 279 of 288 outputs to the right paper. On all 1,044 primary papers the solve changed 437 paths. It helped 215, hurt 209 and tied on the other 13, for −0.02 points [−0.12, +0.09] compared with one update.

The [breakdown of every miss](zoom/results/lineage_missed.csv) changes where to invest. At 224 words, 299 of 502 misses have no literal match in the supplied text, three are infeasible under the cue protection, 101 are outside the offered choices, and **99 were available but skipped**. At 48 words the reader skipped 221 feasible hits. We kept the impossible cases in the denominator. Perfect selection from the present choices still leaves other bottlenecks.

### 2 · Repeated inference is essentially tied with the cheapest eligible rival

[Three full services](zoom/evidence/QUEUE-LIVE.md) each processed 10,000 fresh questions with setup, retrieval, proposals, reading, span checks and formatting charged. The [original clock](zoom/src/queue_live.py) stopped after constructing replies. It omitted a second comparison against source text and independent verification of the purchase record. I therefore treat the following as the earlier operating comparison. The [expanded audit](zoom/QUEUE-SWAP.md) charges for both checks. The shared queue took **166.98 seconds** combined. Eight reads per request took 769.875 seconds. The cheapest qualifying alternative with a one-point allowance took **166.80 seconds**. The competitive ratio was **0.999×**. The twofold target required 83.40 seconds or less. That rival shares some field-based features with the queue.

**How much faster than a direct service?** An [earlier two-wave reader](zoom/evidence/SERVICE-TRACE.md) used a conventional locator and a direct ranking to decide what to read. It qualified at the one-point allowance in all three collections. It took **264.91 seconds**, so the queue was **1.586×** faster, losing 0.337 F1 points [−0.562, −0.106] and gaining 0.593 source points [+0.333, +0.860] against it. At unchanged quality and delivery rates, [spreading the setup across any number of fresh blocks](zoom/THEORY.md#1057-when-can-paying-for-the-same-index-only-once-change-the-decision) cannot lift the pooled ratio above **1.685×**. The price per delivered answer has to fall.

* Under **strict parity**, the queue lost 0.573 F1 points against eight reads and gained 0.270 source points. It failed even though only eight reads qualified among the recorded controls.
* With **one point allowed**, it qualified. The ratios by collection were 0.995×, 1.016× and 0.982×. Reselecting the cheapest qualifying rival in 10,000 paired article resamples gave **zero** pooled draws meeting both quality limits and twofold speed at the recorded prices. These draws vary the quality sample and hold clocks fixed.
* The queue spent 75.97 seconds outside the full reader. Keeping that cost fixed leaves 7.43 seconds for 91.01 seconds of reading. That would require roughly **12.25×** faster reading even before considering new overhead. [The later 1.67× result](zoom/evidence/HEMLOCK.md) began with two supplied candidate passages and falls outside this service test.

One later [24-book capture](zoom/evidence/HEATHER-TRAIN.md) makes the cost issue tangible. It spent 7,993 seconds preparing source passages and 108 seconds calculating the path between two measured attention distributions. Holding every other stage fixed, removing all 108 seconds would improve throughput by only 1.011×. These were training measurements under shared load, separate from the 10,000-request service.

[Rebuilt price comparisons](zoom/results/lineage_service.csv) · [Necessary cost reductions](zoom/evidence/RUE.md)

### 3 · Adaptive computation has the strongest partial service result

On a familiar set of 2,048 questions, [choosing where to spend 1,535 full reads](zoom/evidence/CASHEW.md) scored **85.39 F1 versus 81.67** for the best equal-work mixture. The paired gain was +3.71 [2.63, 4.14]. With a one-point allowance the measured work ratio was 2.0009× [1.26, 3.17]. The required quality, read reduction and positive gain coincided in **86 of 10,000** article resamples. Strict parity failed. This describes stability on the observed questions.

**I [repeated the service after replacing its equilibrium reader](zoom/evidence/SWITCH.md).** One update retained +3.48 of the +3.71 points over the fixed mixture. Independent gains retained +3.44. The equilibrium reader led the stronger replacement by +0.23 [−0.15, +0.41]. One update moved 70 full calls to different addresses, yet only 38 of 2,048 final answers changed their source or boundary. The decision to spend work selectively matters more in this comparison than the solver choice. All three keep position information. None runs the original field generator.

We can [exchange the proposed words and the schedule independently](zoom/evidence/SWITCH-PATHS.md). Comparing equilibrium with one update, the schedule accounted for +0.237 F1 [−0.093, +0.559] and the proposed words for −0.005 [−0.075, +0.029]. We also held each question's full-reader observations fixed and reran the allocation. That preserved the observed split. Both intervals include zero.

The [clock](zoom/results/lineage_adaptive_time.csv) matters. The adaptive reader took 16.37 seconds. A qualifying fixed policy took 20.72 with two additional hard-case limits, another adaptive setting took 16.24, and a fixed policy using only the two aggregate limits took 15.17. The last policy did not meet the two extra protections. This is a useful result about assigning work and a warning about how broadly we can claim it transfers.

**Would a better spending limit solve this?** On these fixed observations [even a perfect decision about when to stop](zoom/evidence/SWITCH-LIMIT.md) still misses the one-point joint standard on at least 5,989 of 10,000 draws. That optimistic bound permits a different schedule, compact suggestion and stopping point on each draw. With individual answer labels, choosing checks separately for each question retained 583 of 1,535 checks and scored 87.31 F1. This is diagnostic. A live method cannot see the labels.

**The clearest remaining gap is access to the right passage.** Of 2,048 questions, 27 had the source ranked fourth or later by the locator. Those cases span 17 articles. Even an evaluator with the labels and [all the answer spans the three adaptive runs bought](zoom/evidence/SWITCH-SUPPORT.md) could meet the four one-point quality floors in at most 6,614 of 10,000 draws. Giving it the missing passage replies for just those 27 raised the ceiling to 9,992. This second calculation holds the original purchases fixed, drops the cost requirement and gives the reader favorable choices. It isolates the value of access.

[Checking each actual purchase](zoom/evidence/SWITCH-ACCESS.md) located the mistake more precisely. All three readers opened all 27 questions. Each checked the right passage on 17 and other passages only on ten. Ranking by low source confidence put 23 of the 27 in the first 191 positions, versus 11 for our opening priority. A warning signal exists. We have yet to show how to choose the right next passage, pay for it and use it correctly.

## How far have we drifted?

**The split is already visible in the [first application release](https://github.com/arjmandi/vectorai/commit/c996747).** I [traced all 25 releases before this review](zoom/evidence/HISTORY-TRACE.md). The application code reused the books, encoder and fitted attention records. I found no explicit call to the original generator or copy of its weights. That check can miss indirect dependencies, so I also followed ten headline results through their actual code. The key distinction is whether changing only the way we solve the equation changes the result.

| Work to keep | What caused the gain | What it can support |
|---|---|---|
| [First numerical pilot](PILOT.md) | The harmonic description saved 91.79% on the predicted control and 9.44% on measured tides at 10 mm. A direct sum tied the oscillator. Zero measured station-years passed the original hurdle. | A good source model matters. A differential form alone did not secure an advantage. |
| [Learning how attention changes](zoom/evidence/TANGENTS.md) | Derivative supervision lowered ordinary response error from 7.30% to 6.64% on two novels. On [four more](zoom/evidence/RAYS.md), 7.14% became 5.62% at ordinary strength but 13.42% became 14.45% at doubled strength. | **Core science.** Better training signals are plausible. The tested solver deserves no credit for a writer-only change. |
| [Solving a learned word equation](zoom/evidence/FEATHER.md) | With the same paragraph already chosen, equilibrium beat one update by +0.91 F1 [0.65, 1.17] on 30,000 questions. It lost 0.34 [−1.07, +0.42] on AdversarialQA. In a [richer equation](zoom/evidence/JUNCTION.md), one question exchange plus a full passage solve beat repeated joint equilibration on all five panels. | **Related science.** A genuine learned energy can help a local answer. This still reads passage features at question time. |
| [Local term propagation](zoom/evidence/GUTEN-CONTROLS.md) | On 3,000 book questions, adding a distance field raised first hits from 58.00% to 61.33%. The lead fell from 3.33 points to 0.73 after reranking. A Gaussian positional model tied the full reader at 66.70%. | **Useful location signal.** All these calculations can run directly. No second AI generated a field in this comparison. |
| [Large field solvers](zoom/evidence/STRIDE.md) and [adaptive grid](zoom/evidence/HOLLY-BOOKS.md) | The numerical study traversed 68.7 billion sites and queried a much larger implicit domain. On actual books, two-word cells certified 1,765 of 1,800 placements before extra lookups, but took 8.55 s versus 0.61 s directly. | **Numerical work.** Count existing observations, time construction, and distinguish a generated test signal from book meaning. |
| [Linked evidence](zoom/evidence/SCROLL.md), [quotation boundaries](zoom/evidence/PUNCT.md) and [adaptive verification](zoom/evidence/SERVICE.md) | Disjoint windows, compact offsets and well-placed additional calls. The quotation index fell from 583 to 271 MB with the original words still available. | **Separate reading system.** Keep its practical value even if the original hypothesis fails. |

### What survived the strongest check on the scientific idea?

Consider **one identical storage budget**, 399,360 bytes per book for a single attention operation. A [new comparison of 72 records](zoom/evidence/MATCHING.md) puts the original scientific result in perspective. A derivative can teach the writer what changes when attention becomes more concentrated. A direct writer can spend the same teacher-value budget observing more answers at the strength it expects to see.

| Relative attention error, smaller is better | Ordinary queries | Doubled queries |
|---|---:|---:|
| Best derivative fit at each endpoint | 4.55% | 14.45% |
| Best new adaptation of two published selectors | 5.78% | 16.00% |
| Best local direct fit at each endpoint | **3.08%** | **13.37%** |

These are retrospective choices. If we must keep **one fixed record** and mix those two query distributions, the derivative fit wins from 0.81% to 18.10% doubled queries. At a 5% share it cuts response error from 8.15% to 7.11%, +1.04 points [1.03, 1.05]. The earlier [16.68% crossover](zoom/evidence/LINEAGE.md) compared just two selected readers. The new comparison takes the best of every eligible method at each mixture. This is a result about training a compact attention approximation. We have no measured reason to expect the winning artificial mixture in a reading service.

**What did we get back about the books?** The full attention-mass score and all three winning compact records always picked *This Side of Paradise*, giving **77 of 406** correct titles at each strength. A simple mean of contextual vectors found **360** and a nearest-paragraph score found **390**. The first score throws away most coordinates.

**Could a fixed bonus for each book repair it?** [An exact search](zoom/evidence/TITLE-PAIR.md) gave the reader all 406 correct labels and let it choose those bonuses. That raises 77 to at most **182** at ordinary strength and **193** at doubled strength. Across all 72 same-size records, even the most favorable result was 200. A less demanding test revealed some information. Give the reader two questions and tell it their two titles, one each. It assigned them correctly 67.27% of the time [62.72, 71.66], against 99.35% for the simple centroid. This is a limit on reading that particular scalar. The paired edit result above shows why identifying which book a question belongs to can be much easier than distinguishing its meaning.

## How we stand against published systems

**We have made direct comparisons on individual operations, adaptations of published methods, and paper-only comparisons.** That is enough to challenge several of our claims. The full application benchmarks remain open.

| Area | Measured here | Published reference and remaining gap |
|---|---|---|
| Book attention compression | The [four-book comparison](zoom/evidence/MATCHING.md) tested the released highest-attention selector on 24 reference cases and compared whole-book adaptations. Both the simpler local writer and a derivative fit beat the new controls at ordinary strength. | [Attention Matching](https://proceedings.mlr.press/v306/zweiger26a.html) and [KV-Surgeon](https://arxiv.org/abs/2610.25933) address reducing caches. These are local adaptations to unmasked MiniLM projections at severe compression ratios. The paper tasks, head budgets and downstream models differ. |
| Semantic zoom | The [GutenQA](zoom/evidence/GUTEN-RETRIEVAL.md) reader got 66.70% first-passage recall with 363 words on average. [Scientific summaries](zoom/evidence/LADDER.md) and [negation](zoom/evidence/LANTANA.md) expose weaknesses. | [LumberChunker, Table 1](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4) reports 48.28% recall at one using a different retrieval pipeline. [SciZoom](https://arxiv.org/pdf/2603.16131#page=5) scores distinct summary targets. [ZoomRAG](https://aclanthology.org/2026.findings-acl.1643/) retrieves across scales. None of those paper scores establishes a matched win at 48, 112 and 224 words. |
| Repeated inference | We ran complete local services and isolated reader comparisons. The competitive total was a tie. | [Cartridges at Scale](https://arxiv.org/abs/2606.04557) reuses trained document caches. [WARP](https://arxiv.org/abs/2501.17788) optimizes multivector retrieval. Neither has been timed here as part of the same complete, quality-matched service. |
| Adaptive computation | [Adaptive-k style](zoom/BEACON.md) alternatives, mixtures and stopping policies were tested. A published beam reader ran on the same pair selection task. | [Adaptive-k](https://aclanthology.org/2025.emnlp-main.1017/) and [Adaptive Re-Ranking](https://arxiv.org/abs/2606.25249) change reading or reranking work. They must be priced together with the downstream answerer. [Beam Retrieval](https://aclanthology.org/2024.naacl-long.96.pdf#page=7) provides a strong external check on **one stage**. |

A [fresh audit of the published GutenQA data and scoring code](zoom/evidence/GUTEN-AUDIT.md) reproduced all our 10,000 book-level rows. The reported paper and notebook means cannot be obtained by counting hits on this exact release with 30 questions per book. Without the original rankings and denominator, the difference remains unexplained. Of 2,001 correct first passages here, only **14** fit whole at 48 words. [Recomputing with distances alone](zoom/evidence/GUTEN-CONTROLS-INPUTS.md) reproduced every analytic peak and location across 4,323,000 regions. That identity leaves room for a useful location signal, but gives no reason to credit AI generation with producing it.

**How much of 66.70% depended on the field?** I [reran the neural readers independently](zoom/evidence/GUTEN-CONTROLS.md) on every method’s own choices across all 100 books. Omitting the location calculation lost 22 out of 3,000 first hits, +0.73 points for the field [+0.17, +1.33]. A [conventional positional language model](https://www.cse.iitb.ac.in/~soumen/readings/papers/LvZ2009positional.pdf#page=3), adapted to the same regions with a 36-word Gaussian, tied our **2,001**. Each found 31 the other missed. The simultaneous interval versus the strongest direct positional alternative was [−0.60, +0.50] points. Position helped. Our particular equation showed no advantage over the simpler positioning rule.

The [HiChunk comparison](zoom/evidence/WISTERIA.md) shows why the evaluator matters. At 4,096 **tokens**, our reader reached **55.70%** under the comparison procedure, below the [paper's 65.53%](https://aclanthology.org/2026.acl-long.1372.pdf#page=7). On exactly the same 3,000 returned contexts we found 79.37% complete literal quotes or 86.63% matches with symmetric normalization. The evaluator's one-sided edit and a discrepancy in average book lengths prevent a clean matched claim. We retain 55.70% for the planned comparison.

### The external comparison that changed my judgment

We [rescored the authors' actual passage selections](zoom/evidence/PAIR-RELEASE.md) alongside the locally run model. This changed the conclusion on MuSiQue. The task was to find the support set in a supplied pool. On 2Wiki our reader predicted the hop count while the public procedure used the question type.

| Questions | Our system | Authors' answers | Our difference [95%], points |
|---|---:|---:|---:|
| [HotpotQA](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/hotpot_pred_best_retr.json), 7,405 | 7,231 | 7,204 | +0.36 [+0.08, +0.65] |
| [Two-hop MuSiQue](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/musique_pred_best.json), 1,252 | 752 | 1,051 | **−23.88 [−26.68, −21.09]** |
| [2Wiki](zoom/evidence/TWOWIKI.md), 12,576 | 12,496 | 12,569 | −0.58 [−0.72, −0.45] |

The earlier MuSiQue gain of **+8.71** was over a HotpotQA checkpoint transferred to another dataset, which got 643 correct. The authors' MuSiQue file reproduces both reported scores over all 2,417 questions. On the two-hop subset our 250 early exits got **249 versus 247** correct. The other 1,002 cases got **503 versus 804**. Even an expert with the answer key could select at most 1,025 correct sets among 81 local policy outputs and the four preliminary pairs. The most pressing weakness here is the final reader and what it can retrieve.

On HotpotQA the released scores coincide with [Beam's width-one row](https://aclanthology.org/2024.naacl-long.96.pdf#page=7). Local **width two** reached 97.50% against the paper's 97.52%. Our lead over the port was +0.15 points [−0.07, +0.36]. A simple gap policy got one fewer pair than we did. [GenDec](https://arxiv.org/pdf/2402.11166#page=7) reports 98.02% exact but its reported pair of metrics does not fit [our fixed two-item scoring convention](zoom/evidence/PAIR-RELEASE.md). We cannot claim leadership.

On the [768 timed cases](zoom/results/pair_release_clocks.csv) our primary rule took **62.78 seconds** versus 817.31 for the locally running Beam and 67.51 for a same-allowance gap rule. That is **13.02×** and **1.075×** respectively. With a larger risk allowance, a gap rule took 44.62 seconds and lost one pair relative to us, still beating the local port. Charging for loads and jointly resampling quality and time gave **zero of 10,000** draws meeting both quality limits and twofold speed over the cheapest eligible rival, under either tolerance. There are no timings for the authors' saved outputs.

### Does the stopping rule survive a better final reader?

[Keep each decision to stop and swap only the deferred results](zoom/evidence/PAIR-FALLBACK.md). On MuSiQue this raises our 752 to 1,053, two ahead of just using the released predictions. Yet the primary rule needs 1,002 full decisions. The **least** any of our 50 existing rules needs is **678**. Halving the cost in full decisions allows at most **626**, even before we pay for deciding when to stop.

HotpotQA is more encouraging. An existing conservative rule, examined after seeing the results, preserved every one of the released reader's 7,204 correct pairs and gained seven more. It needed **2,820 of 7,384** full decisions and scored +0.95 points [0.54, 1.37] over the best fixed mixture at that many calls. But it used **7,261** small-model checks. A simple gap rule got the same total correct with 3,075 full decisions and just 3,982 small checks. If a small pass costs more than **7.78%** of a full decision, the simpler rule is cheaper at constant prices. We have useful evidence for selective work here. These are replayed choices without a new service time.

## What I would fund next

**First, make any further scientific work conditional on a successful decoder.** The paired edit test removed the current scalar route from contention. Require the exact, full vector response to support the correct answer and the right source before spending on compression or a generator. Use the same questions on unseen books and paired edits that swap a person, reverse a negation or alter an exception. Hold out entire titles from selection. At the same stored bytes, compare a direct compact writer, the derivative-trained writer read directly, and that **identical record** read via generated fields at several resolutions. Include a direct numerical solution at the same tolerance. Block access to the original matrices for compact methods. Charge any source, index, weights, fitting and verification they use. Keep the text available on equal terms for the separate exact-quotation comparison.

For each query hold output length fixed while varying numerical resolution. Then hold numerical precision fixed while varying output length. Score whether answers flip when they should, whether the right sources are present and whether fidelity improves on difficult questions. If direct evaluation of the same record gives the exact answer, the generator must show a benefit in wall time, working memory or controlled early exit at matched quality. Judge any application claim by the [unchanged acceptance tests](zoom/GOALS-UPDATE.md).

**Second, give evidence reading its own benchmark.** The two results worth independent reproduction first are finding separated sources on books and verifying source pairs quickly. Use a strong reader that can also choose multiple sources, match word and compute budgets, report full costs from raw input, and keep a fresh transfer collection untouched until selection ends. Measure source accuracy, faithful answers and time rather than overlap alone.

**Third, decide whether to move.** If the writer helps meaning and direct reading still wins, retain a project in compact queryable memory and retire the second solver for this equation family. If the differential operation adds no transferable benefit, keep the evidence reader on its own merits. Only then consider another application. Among the [original ten](APPLICATIONS.md), change detection across versions is an attractive next scientific test because a changed answer can be checked directly. It is a hypothesis, with no demonstrated advantage yet.

No new application is required to make this decision. The immediate question is whether changing only the field changes what a reader can correctly recover, or what it costs to do so.

---

**Evidence boundary.** The new [audit](zoom/LINEAGE.md) reuses familiar panels. It reselects competitors in paired draws and retains original denominators. Intervals describe sampling uncertainty on those panels. They do not account for the full history of model search. An incomplete training run, a theoretical upper bound and a measured user outcome carry different evidentiary weight. No pending result is counted here.
