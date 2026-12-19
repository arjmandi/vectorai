# Vectorai, first-round contributions

**The most reusable results were ways to find scattered evidence, allocate a fixed word budget, and decide which questions deserve another read.** The experiments also isolated where the original field solver failed. None of the three complete application goals passed the [final acceptance tests](zoom/GOALS-UPDATE.md).

This archive covers the work preceding the request to recast text encoding as a coupled inverse problem. Its scientific starting point was an image of a direction field. Its endpoint was the [decision review](REVIEW.md) and the associated checks on retrieval, evidence and cost. The [current hypothesis](../HYPOTHESIS.md) begins a separate round. There are no current-round scores in the tables below.

**Full inventory** · [470 evidence reports](EVIDENCE.md) · [1,072 protocols, plans and study documents](STUDIES.md) · [20 foundational documents and the commit history](HISTORY.md) · [Reproduction guide](zoom/REPRODUCE.md)

## Contributions at a glance

| Area | Contribution worth keeping | Strongest qualification |
|---|---|---|
| Information retrieval (IR) | Retrieved the complete target phrase in the first passage on **2,001 of 3,000** book questions. Linked excerpts recovered evidence that could never fit in one continuous window. | A Gaussian position score tied the first result. Other linked readers matched or exceeded the second. |
| Semantic zoom | **68.32% → 85.26%** complete evidence coverage by sharing words across statements on the same document. Transferred to contracts and reading comprehension. | This changed how a total budget was distributed. The strict 48, 112 and 224 word test remained open. |
| Cheaper repeated inference | **4.00×** faster preparation and delivery on 60 books than the earlier implementation. Developed a shortened reader and timed complete services. | Against the fastest qualifying rival on the 30,000-request comparison the ratio was **0.999×**. |
| Adaptive computation | **+3.71 F1 points** at equal mean work on 2,048 questions. Recovered **9,984 of 10,000** eight-read decisions in a separate three-read experiment. | Answer quality, agreement with a more expensive reader, counted calls and elapsed time are different measurements. |

Reported brackets are the source studies’ uncertainty intervals. Comparators, sampling units and eligibility vary. Follow the links for the analysis and original denominators. Many follow-ups reused familiar panels. A local lead does not establish a general state-of-the-art result.

## 1. Information retrieval

**Finding the evidence in a book.** The system combined lexical and embedding search with position-sensitive scoring, neural reranking and answer-span estimates. It searched 36,917 passages in 100 books. The book was supplied, the passage was unknown. All 526 questions with no literal match anywhere stayed in the denominator. The first passage averaged 363 words. [Retrieval protocol and results](zoom/evidence/GUTEN-RETRIEVAL.md) · [Published-data audit](zoom/evidence/GUTEN-AUDIT.md)

| Stage on the same 3,000 questions | First passage contains the complete phrase |
|---|---:|
| BM25 on original passages | 1,660 · 55.33% |
| Four lexical and dense signals | 1,740 · 58.00% |
| Add the proximity field | 1,840 · 61.33% |
| Full neural combination | 2,001 · 66.70% |

The field added 3.33 points [2.60, 4.10] before reranking. After reranking, removing the position signal cost 22 hits, or 0.73 points [0.17, 1.33]. A conventional Gaussian proximity model also found 2,001, with 31 unique hits in each direction. The [sparse evaluation proof](zoom/THEORY.md#760-a-location-field-on-the-words-of-a-book) and [4,323,000-region check](zoom/evidence/GUTEN-CONTROLS-INPUTS.md) showed why direct distance calculations could reproduce the local maxima. [Matched controls](zoom/evidence/GUTEN-CONTROLS.md)

**Finding evidence spread across a novel.** At 4,096 words, linked passages recovered every required paragraph on 54.27% of questions averaged across 19 titles, versus a 33.25% ceiling for the best possible single interval even with the answers available. The difference was +21.02 points [18.09, 24.07] on 1,861 eligible questions. Keeping all 1,953 questions gave 52.87% versus 32.35%. Other linked methods reached 54.51% and 55.25%. The gain came from letting the display include distant passages. [Window construction](zoom/evidence/WINDOWS.md) · [Linked excerpts](zoom/evidence/SCROLL.md) · [386 competing policies](zoom/evidence/NOVEL-CONTROLS.md)

**Finding all supporting documents in supplied pools.** We compared exact sets against the authors’ released Beam Retrieval decisions, keeping the same questions. [Independent rescoring](zoom/evidence/PAIR-RELEASE.md) · [2Wiki protocol](zoom/evidence/TWOWIKI.md)

| Dataset | Vectorai | Released decisions | Difference in points |
|---|---:|---:|---:|
| HotpotQA | 7,231 / 7,405 | 7,204 / 7,405 | +0.36 [0.08, 0.65] |
| Two-hop MuSiQue | 752 / 1,252 | 1,051 / 1,252 | −23.88 [−26.68, −21.09] |
| 2Wiki | 12,496 / 12,576 | 12,569 / 12,576 | −0.58 [−0.72, −0.45] |

The earlier MuSiQue lead compared to a model transferred from HotpotQA. The dataset-specific release reversed that conclusion. Against a wider locally executed Beam model, the HotpotQA difference was +0.15 [−0.07, 0.36]. On 13 [NanoBEIR collections](zoom/evidence/NANOBEIR.md), the frozen word-pair feature fell from 59.31 to 58.33 mean nDCG@10 relative to the direct comparator. These checks identify the limits of transfer.

## 2. Semantic zoom

**Nested views.** Freeze each question, expand its evidence, and keep earlier positions. The 60-book panel tracked complete target phrases out of 1,800. [Original windows](zoom/evidence/GUTEN.md) · [Forecast correction](zoom/evidence/ACACIA-BOOKS.md) · [Retrospective audit](zoom/evidence/LINEAGE.md)

| Procedure | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Initial continuous windows | 675 | 957 | 1,126 |
| Selected corrected forecasts | 787 | 1,137 | 1,298 |
| Best per width among 28 nested direct choices | 787 | 1,152 | 1,302 |
| Best per width among 23,338 eligible comparisons | 788 | 1,157 | 1,302 |

The correction improved the forecast objective for 1,799 requests and left one unchanged. That guarantee did not translate into better choices at every width. On 509 four-source questions, even the correct four paragraphs could fit at 224 words in only 16 cases. [Feasibility calculation](zoom/evidence/DAHLIA.md)

**Sharing a budget.** On 109 documents, the planner used 698,791 words across the displays versus 698,792 for independent limits. It gained 532 complete views across three widths, with mean coverage rising 16.94 points [15.31, 18.63]. Marking quality was held fixed. [Allocation proof and measurements](zoom/evidence/ELASTIC.md)

| Transfer panel | Fixed limits | Shared allowance | Complete coverage gain |
|---|---:|---:|---:|
| CUAD | 2,265 / 3,732 | 2,739 / 3,732 | +12.70 [10.54, 14.79] |
| MultiRC | 1,303 / 2,859 | 1,500 / 2,859 | +6.89 [5.33, 8.46] |

[Transfer study](zoom/evidence/TRANSFER-ZOOM.md) also found 42 fewer first hits on MultiRC. More complete displays and a better first answer need separate tests.

**Concise answers, summaries and negation.** After correcting the GPU mask, increasing context from 256 to 1,536 words raised concise-answer F1 from 27.00 to 30.52 on the second novel panel, +3.518 [0.029, 7.145]. On 96 papers the method beat local Qwen3 4B by 7.08 ROUGE-L points, but one weighted update retained 7.02 points. On 1,044 papers the three-level gain over the matched direct comparison was +0.07 [−0.04, 0.18]. Under corrected complete-group negation scoring the 224-word result was 482 of 1,402 (34.38%), below the strongest local control at 38.16%. [Corrected novel answers](zoom/evidence/TURN-REVISED.md) · [Scientific summaries](zoom/evidence/PAPER-TRACE.md) · [Three-level study](zoom/evidence/LADDER.md) · [Negation correction](zoom/evidence/CONDA-SPLITS.md)

**Exact quotation boundaries.** The punctuation index stored break types and regenerated legal spans from retained source text and offsets. On 60 books its component fell from 314.41 MB to 2.22 MB, reducing the entire searchable index from 582.86 MB to 270.67 MB with exact boundary reconstruction. This is a 2.15× index reduction. The codes alone cannot recover the words. [Method and reconstruction checks](zoom/evidence/PUNCT.md)

## 3. Cheaper repeated inference

The project timed writing, retrieval, proposals, reading and formatting at increasing levels of completeness. The main lesson was how much the comparator and the starting point of the clock matter.

| Operation | Measured result | Limit on the claim |
|---|---|---|
| [Book encoding](zoom/evidence/SPARSE-WRITE.md) | 3,720.75 s → 464.24 s on 60 books, 8.01× | GPU half precision versus one CPU thread. Competitors can use the same hardware. |
| [Prepare books and answer 1,800 questions](zoom/evidence/POOL-LIVE.md) | 501.88 s → 125.47 s, 4.00× | A new encoder replaced the old one. Against three fixed reads using the new memory, the ratio including preparation was 1.005×. |
| [Two-stage planner](zoom/evidence/CEDAR-LIVE.md) | 2,701 complete quotations in 16.54 s versus 2,684 in 20.29 s | 1.23× on prepared books. |
| [Deferred reads](zoom/evidence/DEFER-LIVE.md) | 2,725 complete views in 27.82 s versus 2,684 in 35.15 s | 1.26× on prepared books, 1.002× including preparation. |
| [Shortened reader](zoom/evidence/HEMLOCK.md) | 6.95 s → 4.16 s for 1,024 questions, 1.67× | Supplied source and distractor. F1 was 88.42 versus 89.20 original and 89.85 adapted. |
| [HotpotQA pair selection](zoom/evidence/PAIR-RELEASE.md) | 62.78 s for 768 questions versus 817.31 s for local Beam, 13.02× | The same-risk gap rule took 67.51 s for the same 752 correct decisions, reducing the lead to 1.075×. This clock covers selection in a supplied pool. |

**The 10,000-request test.** Across three collections of 10,000 fresh questions each, the queue took 166.98 s versus 769.875 s with eight reads, 264.91 s for an earlier qualifying direct service, and 166.80 s for the cheapest qualifying alternative, which shared some field features. These ratios are 4.61×, 1.586× and **0.999×** respectively. Strict parity failed. With a one-point allowance the target time was 83.40 s. None of 10,000 article resamples met both quality and twofold speed at the recorded prices. Two additional independent checks were outside the original clock. The proposed expanded audit remained unfinished. [Original clock](zoom/evidence/QUEUE-LIVE.md) · [Direct comparison and cost bound](zoom/evidence/SERVICE-TRACE.md) · [Expanded audit plan](zoom/QUEUE-SWAP.md)

## 4. Adaptive computation

| Contribution | Result | What the result means |
|---|---|---|
| [Allocate checks across requests](zoom/results/reopening_live_test.csv) | A mean of three checks retained 9,984 of 10,000 eight-read source-and-span decisions. A cap of three retained 9,621. | Measures agreement with an expensive reader. Both alternatives took similar time. |
| [Predict the source](zoom/evidence/BEACON.md) | 2.167 full reads versus 7.387 for the best mixture of 27 fixed plans | Counted work at four pooled one-point limits on three familiar collections. |
| [Use uncertainty in the answer span](zoom/evidence/CONDUIT.md) | +0.836 F1 [0.595, 1.074] with one full read and one smaller proposal on average | The pooled result did not carry to each queue or the transfer sets. |
| [Strengthen the fixed alternatives](zoom/evidence/YARDSTICK.md) | A mixture from 1,908 fixed entries needed 2.33× as many reads as the primary rule and 2.74× as many as the lexical variant | Equal-work gains disappeared on SQuAD development. Adversarial questions favored fixed alternatives. |
| [Protect late winners](zoom/evidence/SHIELD.md) | Disagreement fell from 5.85% to 0.23% | The protection raised work from 5.10 to 7.84 reads out of eight. |
| [Allocate 1,535 reads over 2,048 questions](zoom/evidence/CASHEW.md) | 85.39 versus 81.67 F1 at equal mean work, paired gain **+3.71 [2.63, 4.14]** | The one-point work ratio was 2.0009× [1.26, 3.17]. Only 86 of 10,000 article draws passed all three conditions. |

On the [live service](zoom/evidence/MACADAMIA-TIME.md) the adaptive reader averaged 16.37 s. The fastest fixed alternative qualifying on four limits took 20.72 s. With two overall limits a fixed rival qualified in 15.17 s. [Replacing the equilibrium solver](zoom/evidence/SWITCH.md) with one update retained +3.48 of the +3.71 F1 points. Selective allocation explains most of this gain.

## 5. Scientific and engineering foundations

* **From a picture to an equation.** The calibrated reader inferred $y'=y-x$ with $y(1)=1$ and recovered $y=x+1-\exp(x-1)$. A 13-byte record stored the fitted hypothesis. Rendering tests covered widths of 512–8,192 pixels. [Pilot](PILOT.md) · [Reconstructed field](output/Direction-field.svg)
* **A progressive numerical representation.** At 10 mm maximum sample error the oscillator code saved 91.79% on predicted tides and 9.44% on measured tides. None of the 23 measured station-years passed the original hurdle. A direct harmonic sum tied the oscillator. [Design](DESIGN.md) · [Length and precision tests](PILOT.md)
* **Attention and learned fields.** The two-novel test linked a potential to an attention operation numerically to within $2.2\times10^{-15}$. A second model generated velocities. Sampling 2.508 billion velocities per method at 65,537 nodes left support retrieval at 33 of 72, versus 43 with direct weighting. A reversible identity channel recovered normalized tokens exactly. It carried explicit source information. [Book study](bookfield/README.md) · [Theory](bookfield/THEORY.md)
* **Separating the writer from the solver.** The fitted 1,598,190 bytes per book represented 34.8× and 46.7× reductions relative to a virtual layer’s original float16 keys and values. At 256 query rows the optimized direct route was about 12× faster and more accurate than the generated route on the same coefficients. [Matched clocks](zoom/evidence/LINEAGE.md) · [Attribution study](bookfield/ATTRIBUTION-RESULTS.md)
* **Training with derivatives.** Attention response error at ordinary query strength fell from 7.30% to 6.64% on two novels and from 7.14% to 5.62% on four more. At double strength the latter changed adversely from 13.42% to 14.45%. [Two novels](zoom/evidence/TANGENTS.md) · [Four-book transfer](zoom/evidence/RAYS.md)
* **Learning a local equation.** With the passage supplied, solving a learned equilibrium gained +0.91 F1 [0.65, 1.17] over one update on 30,000 familiar questions. The difference on AdversarialQA was −0.34 [−1.07, 0.42]. [Word equilibrium](zoom/evidence/FEATHER.md) · [Joint updates](zoom/evidence/JUNCTION.md)
* **Proofs and failure analysis.** The work bounded the effect of grid refinement, distinguished score stability from truth, and separated missing evidence from errors after evidence was supplied. The paired edit test recovered both versions of only two out of 1,107 required changes at either 33 or 65,537 nodes with the fixed derivative record. [Mathematical results](zoom/THEORY.md) · [Grid limit](zoom/evidence/GRID-LIMIT.md) · [Edited answers](zoom/evidence/SCOPE-PAIR.md) · [Multiple sources](zoom/evidence/CUBE.md)
* **Measurement quality.** The team isolated a GPU mask failure with synthetic attention, checked packed-score precision and separated small inference differences from the effect of refitting. Training also covered 37,273 questions for a smaller reader. [GPU correction](zoom/evidence/TRIANGLE.md) · [Precision](zoom/evidence/GAUGE.md) · [Refit sensitivity](zoom/evidence/BIRCH-CROSS.md) · [Smaller reader](zoom/evidence/LINDEN.md)

## 6. What remains available

[Original field explorer](output/Vectorai.html) · [Book-field lab](bookfield/output/Book-field-lab.html) · [Zoom reader](zoom/output/Vectorai-Zoom.html) · [Field reader](zoom/output/Vectorai-Field.html) · [Quotations](zoom/output/Vectorai-Quotations.html) · [Passages](zoom/output/Vectorai-Passages.html) · [Illustrated review](zoom/output/pdf/Vectorai-Review.pdf)

The [release trace](zoom/evidence/HISTORY-TRACE.md) found no explicit dependency on the original field generator in the first 25 application releases. The archive preserves those results as evidence about research on reading systems. The later [coupled representation test](../gate1/REPORT.md) asks a different question about what the equation itself stores.

The first-round snapshot includes **unfinished** work on [book ranking](zoom/NOVEL-BGE.md), [quotation costs](zoom/PUNCT-PRICE.md), [coefficient selection](zoom/PURSUIT.md) and [queue verification](zoom/QUEUE-SWAP.md). Their plans, code and available checks are preserved. No new application win is inferred from them. The [historical README](README.md) and [detailed research log](zoom/STATUS.md) retain earlier language and provisional conclusions.
