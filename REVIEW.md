# Is VectorAI still testing its original idea?

**Decision review · 18 December 2026**  
[Ten-page decision brief](zoom/output/pdf/Vectorai-Review.pdf) · [What we set out to build](resources/book-field-design.png) · [Decision criteria](zoom/GOALS-UPDATE.md) · [Recomputed comparisons](zoom/evidence/LINEAGE.md) · [Results and limitations](zoom/LATEST.md)

## My judgment

**Continue a focused test of the book representation. Pause expansion into new applications. Give the reading system its own goals.** We have enough scientific evidence to justify testing one remaining link. We have much stronger evidence for a useful way to find and present sources. We have no evidence yet of a general advantage from generating a field to solve the equation. **Zero of the three full application tests has passed.**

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

The mean deficit against the 28 nested choices was **−0.35 percentage points [−0.96, −0.17]**. Against one fixed direct method across all widths it was −0.24 [−0.72, +0.04]. A word remaining visible does not certify that the answer preserves its meaning. On [2,057 negation groups](zoom/evidence/PALMETTO.md), one trajectory model got 682, 801 and 806 wholly right versus 709, 823 and 835 for the best direct alternatives. A [three-level summary test](zoom/evidence/LADDER.md) on 1,044 scientific papers gave +0.07 ROUGE-L [−0.04, +0.18] against the matched direct comparison. The first level lost. No study satisfies the full combination of meaning, source identity, protected negation and positive paired gains at every width.

The [breakdown of every miss](zoom/results/lineage_missed.csv) changes where to invest. At 224 words, 299 of 502 misses have no literal match in the supplied text, three are infeasible under the cue protection, 101 are outside the offered choices, and **99 were available but skipped**. At 48 words the reader skipped 221 feasible hits. We kept the impossible cases in the denominator. Perfect selection from the present choices still leaves other bottlenecks.

### 2 · Repeated inference is essentially tied with the cheapest eligible rival

[Three full services](zoom/evidence/QUEUE-LIVE.md) each processed 10,000 fresh questions with setup, retrieval, proposals, reading, checks and formatting charged. The shared queue took **166.98 seconds** combined. Eight reads per request took 769.875 seconds. The cheapest qualifying alternative with a one-point allowance took **166.80 seconds**. The competitive ratio was **0.999×**. The twofold target required 83.40 seconds or less. That rival shares some field-based features, so this measures competition among services without isolating the field.

* Under **strict parity**, the queue lost 0.573 F1 points against eight reads and gained 0.270 source points. It failed even though only eight reads qualified among the recorded controls.
* With **one point allowed**, it qualified. The ratios by collection were 0.995×, 1.016× and 0.982×. Reselecting the cheapest qualifying rival in 10,000 paired article resamples gave **zero** pooled draws meeting both quality limits and twofold speed at the recorded prices. These draws vary the quality sample and hold clocks fixed.
* The queue spent 75.97 seconds outside the full reader. Keeping that cost fixed leaves 7.43 seconds for 91.01 seconds of reading. That would require roughly **12.25×** faster reading even before considering new overhead. [The later 1.67× result](zoom/evidence/HEMLOCK.md) began with two supplied candidate passages and falls outside this service test.

[Rebuilt price comparisons](zoom/results/lineage_service.csv) · [Necessary cost reductions](zoom/evidence/RUE.md)

### 3 · Adaptive computation has the strongest partial service result

On a familiar set of 2,048 questions, [choosing where to spend 1,535 full reads](zoom/evidence/CASHEW.md) scored **85.39 F1 versus 81.67** for the best equal-work mixture. The paired gain was +3.71 [2.63, 4.14]. With a one-point allowance the measured work ratio was 2.0009× [1.26, 3.17]. The required quality, read reduction and positive gain coincided in **86 of 10,000** article resamples. Strict parity failed. This describes stability on the observed questions.

The [clock](zoom/results/lineage_adaptive_time.csv) matters. The adaptive reader took 16.37 seconds. A qualifying fixed policy took 20.72 with two additional hard-case limits, another adaptive setting took 16.24, and a fixed policy using only the two aggregate limits took 15.17. The last policy did not meet the two extra protections. This is a useful result about assigning work and a warning about how broadly we can claim it transfers.

## How far have we drifted?

**The turning point was when we could remove the second model and keep the headline improvement.** The date of the [move to application tests](https://github.com/arjmandi/vectorai/commit/c996747) marks a useful change in focus. Work after that point contains both kinds of result.

| Work to keep | What caused the gain | What it can support |
|---|---|---|
| [First numerical pilot](PILOT.md) | The harmonic description saved 91.79% on the predicted control and 9.44% on measured tides at 10 mm. A direct sum tied the oscillator. Zero measured station-years passed the original hurdle. | A good source model matters. A differential form alone did not secure an advantage. |
| [Learning how attention changes](zoom/evidence/TANGENTS.md) | Derivative supervision lowered ordinary response error from 7.30% to 6.64% on two novels. On [four more](zoom/evidence/RAYS.md), 7.14% became 5.62% at ordinary strength but 13.42% became 14.45% at doubled strength. | **Core science.** Better training signals are plausible. The tested solver deserves no credit for a writer-only change. |
| [Solving a learned word equation](zoom/evidence/FEATHER.md) | With the same paragraph already chosen, equilibrium beat one update by +0.91 F1 [0.65, 1.17] on 30,000 questions. It lost 0.34 [−1.07, +0.42] on AdversarialQA. In a [richer equation](zoom/evidence/JUNCTION.md), one question exchange plus a full passage solve beat repeated joint equilibration on all five panels. | **Related science.** A genuine learned energy can help a local answer. This still reads passage features at question time. |
| [Local term propagation](zoom/evidence/GUTEN-RETRIEVAL.md) | On 3,000 book questions, adding a distance-based field to four signals raised top-one evidence hits from 58.00% to 61.33%, +3.33 [2.60, 4.10]. Reranking took the combined result to 66.70%. | **Useful bridge.** The field has a direct formula. Crediting a second AI with all 66.70% would be unjustified. |
| [Large field solvers](zoom/evidence/STRIDE.md) and [adaptive grid](zoom/evidence/HOLLY-BOOKS.md) | The numerical study traversed 68.7 billion sites and queried a much larger implicit domain. On actual books, two-word cells certified 1,765 of 1,800 placements before extra lookups, but took 8.55 s versus 0.61 s directly. | **Numerical work.** Count existing observations, time construction, and distinguish a generated test signal from book meaning. |
| [Linked evidence](zoom/evidence/SCROLL.md), [quotation boundaries](zoom/evidence/PUNCT.md) and [adaptive verification](zoom/evidence/SERVICE.md) | Disjoint windows, compact offsets and well-placed additional calls. The quotation index fell from 583 to 271 MB with the original words still available. | **Separate reading system.** Keep its practical value even if the original hypothesis fails. |

The most promising scientific result is conditional. In a [new reweighting](zoom/evidence/LINEAGE.md), the selected derivative writer's advantage disappears if **16.68%** [15.94, 17.49] of the probes have double magnitude. This exact tie for the recorded workloads follows by mixing squared errors before taking their root. It does not estimate how often real questions are strong. Keeping the same training directions on both sides still favors derivatives at both strengths. Direct training with more directions is a tougher competitor. None of these changes improved title identification.

## How we stand against published systems

**There is one particularly informative run of a released competitor, several adaptations and several comparisons that remain unmade.** A thorough local sweep can expose a false win. It cannot certify a world ranking.

| Area | Measured here | Published reference and remaining gap |
|---|---|---|
| Book attention compression | At 128 entries per head the [local comparison](zoom/evidence/TANGENTS.md) reached 6.64% ordinary error against 15.87% and 13.44% for two adapted recipes. | [Attention Matching](https://arxiv.org/abs/2602.16284) and [KV-Surgeon](https://arxiv.org/abs/2610.25933) address reducing caches. These are local adaptations to unmasked MiniLM projections, without the authors' full answer tasks. |
| Semantic zoom | The [GutenQA](zoom/evidence/GUTEN-RETRIEVAL.md) reader got 66.70% first-passage recall with 363 words on average. [Scientific summaries](zoom/evidence/LADDER.md) and [negation](zoom/evidence/PALMETTO.md) expose weaknesses. | [LumberChunker, Table 1](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4) reports 48.28% recall at one using a different retrieval pipeline. [SciZoom](https://arxiv.org/pdf/2603.16131#page=5) scores distinct summary targets. [ZoomRAG](https://aclanthology.org/2026.findings-acl.1643/) retrieves across scales. None of those paper scores establishes a matched win at 48, 112 and 224 words. |
| Repeated inference | We ran complete local services and isolated reader comparisons. The competitive total was a tie. | [Cartridges at Scale](https://arxiv.org/abs/2606.04557) reuses trained document caches. [WARP](https://arxiv.org/abs/2501.17788) optimizes multivector retrieval. Neither has been timed here as part of the same complete, quality-matched service. |
| Adaptive computation | [Adaptive-k style](zoom/BEACON.md) alternatives, mixtures and stopping policies were tested. A published beam reader ran on the same pair selection task. | [Adaptive-k](https://aclanthology.org/2025.emnlp-main.1017/) and [Adaptive Re-Ranking](https://arxiv.org/abs/2606.25249) change reading or reranking work. They must be priced together with the downstream answerer. [Beam Retrieval](https://aclanthology.org/2024.naacl-long.96.pdf#page=7) provides a strong external check on **one stage**. |

A [fresh audit of the published GutenQA data and scoring code](zoom/evidence/GUTEN-AUDIT.md) reproduced all our 10,000 book-level rows. The reported paper and notebook means cannot be obtained by counting hits on this exact release with 30 questions per book. Without the original rankings and denominator, the difference remains unexplained. Of 2,001 correct first passages here, only **14** fit whole at 48 words. [Recomputing with distances alone](zoom/evidence/GUTEN-CONTROLS-INPUTS.md) reproduced every analytic peak and location across 4,323,000 regions. That identity leaves room for a useful location signal, but gives no reason to credit AI generation with producing it.

### The most defensible external success

The [released Beam Retrieval comparison](zoom/BEAM.md) is much closer to a fair contest than paper-to-paper arithmetic. Local width-two Beam reached **97.50%** versus the paper's **97.52%** on 7,405 HotpotQA cases. Our calibrated policy located 7,231 pairs versus 7,220, a difference of +0.15 points [−0.07, +0.36]. On 1,252 two-hop MuSiQue cases, it found 752 versus 643, +8.71 [6.63, 10.78]. A simple gap policy also found 752.

On the [768 timed cases](zoom/results/lineage_external.csv) the calibrated reader took **62.78 seconds** versus 817.31 for Beam and 67.51 for the same-allowance gap rule. That is **13.02×** against the released reader and **1.08×** against the nearby control. Another risk setting reached the same 752 correct in 54.57 seconds. These results justify benchmarking verification further. They concern two supporting passages supplied among candidates. They do not prove answer generation, whole-book compression, or the 10,000-question claim.

## What I would fund next

**First, test the scientific dependency.** Use the same questions on unseen books and paired edits that swap a person, reverse a negation or alter an exception. Hold out entire titles from selection. At the same stored bytes, compare a direct compact writer, the derivative-trained writer read directly, and that **identical record** read via generated fields at several resolutions. Include a direct numerical solution at the same tolerance. Block access to the original matrices for compact methods. Charge any source, index, weights, fitting and verification they use. Keep the text available on equal terms for the separate exact-quotation comparison.

For each query hold output length fixed while varying numerical resolution. Then hold numerical precision fixed while varying output length. Score whether answers flip when they should, whether the right sources are present and whether fidelity improves on difficult questions. If direct evaluation of the same record gives the exact answer, the generator must show a benefit in wall time, working memory or controlled early exit at matched quality. Judge any application claim by the [unchanged acceptance tests](zoom/GOALS-UPDATE.md).

**Second, give evidence reading its own benchmark.** The two results worth independent reproduction first are finding separated sources on books and verifying source pairs quickly. Use a strong reader that can also choose multiple sources, match word and compute budgets, report full costs from raw input, and keep a fresh transfer collection untouched until selection ends. Measure source accuracy, faithful answers and time rather than overlap alone.

**Third, decide whether to move.** If the writer helps meaning and direct reading still wins, retain a project in compact queryable memory and retire the second solver for this equation family. If the differential operation adds no transferable benefit, keep the evidence reader on its own merits. Only then consider another application. Among the [original ten](APPLICATIONS.md), change detection across versions is an attractive next scientific test because a changed answer can be checked directly. It is a hypothesis, with no demonstrated advantage yet.

No new application is required to make this decision. The immediate question is whether changing only the field changes what a reader can correctly recover, or what it costs to do so.

---

**Evidence boundary.** The new [audit](zoom/LINEAGE.md) reuses familiar panels. It reselects competitors in paired draws and retains original denominators. Intervals describe sampling uncertainty on those panels. They do not account for the full history of model search. An incomplete training run, a theoretical upper bound and a measured user outcome carry different evidentiary weight. No pending result is counted here.
