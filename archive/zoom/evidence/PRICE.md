# How much precision does a reader actually need?

**A slider can have infinitely many positions and still require only finitely many observations.** On 1,953 novel questions we recovered every exact score and address that could appear in the first eight results for any price between 0 and 1. The minimum policy inspected 7.47% of the available late-interaction document tokens. That fraction measures additional scores, conditional on a specific first-stage index. It does not measure total processing time, storage or truth.

## 1. A differential equation for a reading preference

Ask one question of one edition. A passage $i$ has a learned relevance logit. Transform it to a quantized log probability $a_i$. Let $c_i$ be the quantized log of the passage length. A reader who wants only relevance sets $p=0$. A reader who wants relevance per word uses $p=1$. At an intermediate preference $p$ compare $a_i-pc_i$. Define

$$
E(z,p)=\tfrac12\sum_i(z_i-a_i+pc_i)^2,\quad
\dot z=-\nabla_z E,\quad z(0)=0.
$$

Solving gives $z_i(t,p)=(1-e^{-t})(a_i-pc_i)$. At every positive time the order is identical. The direct computation of the lines is exact. A higher resolution numerical solver cannot extract extra meaning from this equation. A change to $p$ is a change in **preference** and may reorder passages. A change in the allowed prefix or word count at a **fixed** $p$ is a nested zoom. The distinction matters to the user interface.

Represent each coefficient by rounding to units of $2^{-18}$. Order equal scores by original source address. The [integer implementation](../native/price_path.cpp) compares intersections by cross multiplication and tests simultaneous ties separately. The [reader](../src/price_path.py) stores only the potentially displayed lines with addresses. At most eight are active at once in the main experiment, while the mean number needed for the entire continuum was 11.14. A new preference requires no neural pass once this plan is complete.

## 2. Why drawing more points cannot be the proof

Suppose three scores, in tie-breaking order, are $1-3p$, $0$, and $2-6p$. The first wins only at $p=1/3$. A uniform grid containing $2^b+1$ points misses that event for every $b$. There are also narrow **open intervals** with the same issue. The [tests](../tests/test_price_path.py) include a winner missed by a grid of 65,537 points. On real books the effect is measurable.

| Uniform preferences tested | Questions missing a winning line at 8 | At 32 | Questions lacking enough observations to certify every price at 8 |
|---:|---:|---:|---:|
| 2 endpoints | 773 | 1,505 | 1,505 |
| 17 | 96 | 474 | 838 |
| 65 | 32 | 155 | 369 |
| 257 | 10 | 46 | 120 |
| Exact continuum | **0** | **0** | **0** |

[Measurements](../results/price_test.csv). All counts are out of 1,953, with no reference-answer filtering. Missing an actual winner is stricter than lacking a proof. A sample may find every true winner and still leave a plausible unobserved challenger. The 257-point grid disclosed 20,048 tokens on average at eight results. The exact method disclosed 20,055. The main advantage of moving to exact events was correctness.

## 3. A conditional minimum for adaptive computation

Before buying an expensive score, bound it between $L_i$ and $U_i$. Start with each unobserved score at its upper bound. Find the union of all top-eight passages over **every** price. Compute the true scores of any unknown members. Repeat until every possible winner has been scored.

**Why every purchase is justified.** If the unknown passage can win against all competitors at their upper bounds, it can also win if those competitors are replaced by their actual values. An algorithm that never observes that passage cannot distinguish two legal inputs that differ only in its score. It would display a wrong value or a wrong address on one of them. When all optimistic winners are known, lowering the unknown competitors cannot change the result. [Proof, §87](../THEORY.md) · [Plan](../PRICES.md).

This proves a minimum for every nonnegative additive charge under independent closed intervals and a demand for **scored** output. The available information permits any combination of values in the intervals. It does not assert statistical independence of relevance in a book. Membership without scores, known score dependencies, or a differently trained system need different arguments.

**Making useful bounds.** A model using lexical signals and BGE embeddings estimates a cheap logit. A second model uses 32 token responses from a late-interaction model. Twelve high-scoring passages and 20 length-stratified background passages establish the scale of these responses, charged once per question. Clip the second logit to the first ±1 and apply the increasing transformation to log probability. This creates a true bound on the **altered** ranking. It cannot certify the unrestricted ranking. The [guide design](../GUIDES.md) was chosen on validation books. As elsewhere in the study, these are exploratory follow-ups to earlier results.

| Reader, 19 eligible books | Complete at 8 | Complete at 32 | Complete at 1,024 words | Additional tokens for both depth-32 endpoints |
|---|---:|---:|---:|---:|
| BM25 | 25.26% | 35.65% | 27.88% | 0 |
| Cheap guided features | 35.82% | 45.80% | 36.58% | 0 |
| Unrestricted second model | 38.24% | 48.88% | 39.45% | 272,285 |
| Bounded ±1 model | 37.90% | 48.53% | 39.46% | 67,863 |
| Fixed shortlist of 96 plus guides | 38.20% | 48.18% | 39.28% | 15,083 |
| Earlier topic reader | 38.67% | 49.52% | 40.25% | 272,285 |

[Language results](../results/guide_test.csv) · [Paired uncertainty](../results/guide_test_diff.csv) · [Earlier model without conditioning guides](../results/whole_test.csv). The 1,024-word endpoint takes up to 32 whole passages in price-one order. The table averages equally across eligible books, unlike the all-question token totals below. The lexical and BGE stage is not free even when the last column is zero.

Compared with the first estimate, the bounded model gained 2.08, 2.73 and 2.88 percentage points respectively. All three paired 95% lower bounds exceeded zero. Compared with the unbounded model, each lower bound was above −1 point. Against the 96-passage shortlist, all three intervals included zero, at over four times the additional endpoint token work. At 32 the earlier topic reader led by 0.99 points (+0.10 to +1.99). At matching mean endpoint cost a favorable retrospective [mixture of 35 fixed competitors](../results/book_controls_test.csv) led the bounded method by 0.27 points averaged over the three measures (−0.09 to +0.65). Exactness is a different product benefit from maximizing evidence recall.

## 4. Fewer reads can still require too many round trips

At eight results, the minimum method inspected an average of 186.41 of 4,716.88 passages and 20,055 of 268,400 document tokens. At 32 it needed 646.14 passages and 26.23% of token work. The earlier less accurate model could certify the eight-result plan at just 1.27% of tokens. A cheap certificate for weaker information is not a quality gain.

Charge every additional speculative batch against work already proved necessary for that request. If a previously speculative score becomes provably necessary, credit it once. The proof in [§88](../THEORY.md) limits total charged tokens on each request. Forecasts at five prices are used solely to decide which optional passages to buy. A wrong forecast cannot change the returned values or violate the cap.

| Eight-result policy | Mean rounds | 95th percentile | Total tokens relative to minimum | Worst request |
|---|---:|---:|---:|---:|
| Minimum | 21.52 | 47 | 1.000× | 1.000× |
| 25% allowance without later credits | 17.98 | 41 | 1.023× | 1.246× |
| 25% allowance with credits | **9.68** | **24** | 1.163× | **1.250×** |
| At least 64 candidates per round when possible | 4.38 | 10 | 1.396× | 4.272× |
| At least 256 | 2.33 | 4 | 2.082× | 16.283× |

[All policies and depths](../results/rounds_test.csv) · [Original conditions](../PRICE_ROUNDS.md). At 32 results the credited rule reduced 26.04 to 7.97 rounds with 15.66% extra token work. Every inspected plan agreed with the exhaustive scores. These rounds are logical dependencies. Python, matrix sizes, dispatch and memory traffic affect real time.

## 5. The bottleneck moves to the writer

Build each late document vector only on first demand. Under the observation model and without eviction, the union of all individually necessary sets is the smallest possible set of builds. Even with this advantage the token coverage grows quickly.

| Questions per book | First requests in file order | Uniform requests without replacement |
|---:|---:|---:|
| 1 | 4.83% | 7.39% |
| 8 | 30.99% | 31.62% |
| 16 | 42.00% | 42.41% |
| 32 | 54.22% | 52.69% |
| All available questions | 65.89% | 65.89% |

[Cache audit](../results/shelf_union_test.csv). At 32 displayed results the final union was **84.26%**. The first-stage BGE index is still additional. To halve construction work here, the representation itself has to change.

The [revised architecture](../SHARED.md) starts from only a lexical index. Let a block of 16 requests share the new document vectors. For each passage consider whether improving its score could affect the top eight or top 32. For a calibrated probability $p$ and relevance cutoff $t$, an ideal binary observation can increase the expected positive excess over that cutoff by at most $\min(p(1-t),(1-p)t)$. This identifies uncertainty near the boundary. [Section 89](../THEORY.md) gives a joint bound for arbitrary adaptive purchase sequences under a no-spillover assumption. Its [tests](../tests/test_acquire.py) include exhaustive adaptive histories. It bounds expected linear coverage under specified assumptions. It cannot bound the nonlinear probability of collecting all required evidence in a novel.

**What happened.** No one of 550 variants reached all three validation floors. The best under half the validation encoder work for the 16-request batching contract used a simple union of the top 256 prior passages plus reference passages and a single token encoder. On test it spent [38.48%](../results/acquire_test_selected.csv) of the estimated unpadded input tokens of a complete two-encoder build. It scored 36.67%, 48.40% and 38.38%. The differences from the unrestricted guided model were −1.57, −0.48 and −1.07 points. [Paired comparisons](../results/acquire_test_diff.csv). The equal-allowance upside rule spent 39.76% after inventory changes and produced the same three aggregate scores. The chosen policy beat the best fixed local mixture at its own mean construction work by only 0.17 points (−0.06 to +0.28). This cost is an input-token proxy. Counting only the final ranking step would miss most of the price of reading a new book.

## 6. Can a book improve just by being read?

For each title, serve questions in a hashed order and store the addresses emphasized by earlier questions. Never write back their answers, correct labels or future questions. The cheap memory uses word matching. The expensive one scores every passage for the earlier queries. Both expire when the book changes. This test assumes access to a shared public history. An ordinary private reader should disable it.

[Section 90](../THEORY.md) connects passages through earlier queries in a damped gradient flow. Reversibility lets us solve a linear system with one row per earlier question rather than one per passage. At large histories its cubic solve becomes expensive. A pass through each connection once, simple statistics of earlier visits and a model that sees only the current question are the controls. All four models below also get the current dense and token-level scores. The last column equally weights the three complete-evidence rates, first within each edition and then across 19 editions.

| Earlier signals available | 8 passages | 32 passages | 1,024 words | Mean |
|---|---:|---:|---:|---:|
| None | 36.83% | 47.62% | **39.18%** | 41.21% |
| Counts and moments, validation choice | 37.18% | 47.76% | 38.65% | 41.20% |
| One interaction | **37.56%** | 47.85% | 38.73% | 41.38% |
| Equilibrium | 37.32% | **48.47%** | 38.91% | 41.57% |
| Equilibrium using expensive past responses | 36.79% | 47.76% | 38.57% | 41.04% |

[Protocol](../HISTORY_FIELD.md) · [Frozen choices](../output/past_selection.json) · [Results and controls](../results/history_test.csv) · [Paired intervals](../results/history_test_diff.csv) · [Storage and feature time](../results/history_test_cost.csv)

The selected method changed the mean by −0.01 points (95% interval −0.49 to +0.46) versus no history. The solved field changed it by +0.36 (−0.16 to +0.93), or +0.19 versus one interaction (−0.19 to +0.64). The latter comparison at 32 passages alone was positive, +0.62 (+0.33 to +0.93). The evidence is mixed when we look for a cumulative effect. In the last quarter the field led the local control by 0.83 points, yet giving that same trained field zeros for history still led by 0.64 points. For a random order the overall lead was 0.20 points. Shuffling addresses gave +0.11. All three overall intervals include zero. A different trained model can improve results even when its extra input contains no signal.

The largest stored history used 908,224 array bytes. Forming the lexical history features, including the control variants, took 2.31 seconds for all 1,953 requests in a batched replay. The most attractive outcome here would have been to avoid scoring the entire book. Adding moments to the partial reader actually changed mean coverage by −0.15 points (−0.55 to +0.24). There is no case here for making a book's answers depend on other people's questions.

## 7. A new question on a real book, one request at a time

All ten services read 20 original editions and 1,953 distinct within-book questions. Calls were interleaved in a different random order for each question. Every arm receives the necessary index charges for encoding, storage and opening. The indexes are written once per component per title and that measured price is assigned to each user of the component. Shared checkpoint loads are separate. A question starts as a string, and the reply includes actual source passages and a plan. The results here concern CPU services. The [MLX service](SERVICE.md) tests a different request and collection.

| Book reader | Write + reopen, s | Questions, s | Total, s | Median / p95 per question, ms | All support at 8 |
|---|---:|---:|---:|---:|---:|
| BM25 | 2.14 | 0.79 | 2.92 | 0.37 / 0.70 | 25.26% |
| Learned first stage | 785.22 | 45.45 | 830.68 | 22.26 / 32.32 | 35.82% |
| Direct hybrid | 1,620.74 | 86.50 | 1,707.24 | 41.75 / 60.05 | 35.17% |
| Unrestricted scorer | 1,620.74 | 111.13 | 1,731.87 | 50.63 / 95.57 | 38.26% |
| Fixed shortlist of 96 and guides | 1,620.74 | **76.33** | **1,697.06** | 38.17 / 50.47 | **38.26%** |
| Exhaustive, clipped correction | 1,620.74 | 111.10 | 1,731.84 | 50.72 / 95.66 | 38.01% |
| Exact, minimum observations | 1,620.74 | 92.33 | 1,713.07 | 45.90 / 62.46 | 38.01% |
| Exact, 25% with credits | 1,620.74 | 87.28 | 1,708.02 | 43.32 / 59.39 | 38.01% |
| Exact, groups of 64 | 1,620.74 | **81.99** | **1,702.73** | 41.00 / 54.52 | 38.01% |
| Exact, groups of 256 | 1,620.74 | 82.43 | 1,703.17 | 41.14 / 54.53 | 38.01% |

[Protocol](../SHELF.md) · [Timings and results](../results/price_live_test.csv) · [Per request](../results/price_live_test_queries.csv) · [Per edition](../results/price_live_test_books.csv) · [Paired uncertainty](../results/price_live_test_diff.csv) · [Writer](../results/price_live_test_write.csv) · [Model setup](../results/price_live_test_startup.csv)

**What is exact?** On every request the four certified schedules had the same complete winning lines, integer scores, length costs and returned text as the deployed clipped model. The projected document token vectors have signed eight-bit coordinates. The implementation uses integer dot products. The data written for all titles totaled 1.371 GB, compared with 0.829 GB for the learned first stage and 0.063 GB for lexical search. No shared model parameters are in those sizes.

**What changes with precision?** A different, earlier floating-point deployment produced exactly the same ordered top eight on just 799 of 1,953 questions. The same eight appeared in some order on 1,481. The average set overlap was 96.90%. Complete evidence improved on four eligible questions and declined on three. The difference in the book mean was +0.11 points [−0.17, +0.44]. [Drift audit](../results/price_live_test_drift.csv). This is an observed difference between two deployments, which can include batching and encoder effects. Do not treat it as the isolated effect of one quantizer or as an assurance that every quotation survives.

**What saves time?** On these books 64-item groups reduced average rounds from 21.55 to 4.37 and increased mean disclosed tokens from 20,038 to 27,965. Compared with exhaustive clipping they sped up new questions by 1.36× [1.24, 1.48]. With preparation included, the ratio fell to **1.017×** [1.013, 1.021]. The fixed shortlist was faster still. It matched the clipped ordered list for only 42.14% of requests, with a complete-support difference of +0.26 points [−0.28, +0.81]. The 95% intervals resample complete editions, 20 for costs and 19 for language. They measure variation across the books under this run. They cannot capture every system load or hardware effect.

**What happens after the first question?** Opening 17 preferences per saved plan and formatting the passages took **16.03 microseconds per preference** on average for the 64-item policy. This is a local in-memory operation, excluding UI, network and persistence. The same plan can be cached by a direct system as well. A new question still requires retrieval. Charging the cost of a new question for every movement of the slider would exaggerate the advantage.

## 8. Rebuild only what new readers request

An index that is useful after a thousand requests may be a poor choice after sixteen. The follow-up starts with a cold book and takes questions in blocks of up to 16. For each block, select passages by lexical predictions, build any missing ColBERT representations, reuse them for later requests and charge all the work. Test 1,953 requests in 20 title streams. The output is a set of three concrete views, with the original passage coordinates. The service does not promise the all-price scores from §7. This difference and the larger batches preclude a direct ratio between the two runs.

| What gets built | First blocks | All requests | Actual build | New queries | Complete at 8 | At 32 | At 1,024 words |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical only | 36.34 | 50.11 | 33.69 | 16.42 | 31.35% | 41.36% | 32.27% |
| Complete BGE and ColBERT | 1,509.17 | 1,564.40 | 1,498.54 | 65.87 | **38.26%** | **48.91%** | **39.50%** |
| Complete ColBERT | 816.52 | 867.25 | 806.66 | 60.59 | 36.46% | 48.38% | 38.44% |
| Complete ColBERT, score a local shortlist | 811.16 | 834.30 | 806.66 | 27.64 | 36.46% | 47.93% | 38.34% |
| Build on demand at 32 | 177.16 | 421.77 | 387.68 | 34.08 | 36.02% | 46.41% | 37.41% |
| **Build on demand at 256** | **473.68** | **686.52** | **640.96** | **45.56** | **36.46%** | **48.38%** | **38.44%** |
| Build by estimated upside | 474.54 | 719.40 | 671.75 | 47.65 | 36.46% | 48.38% | 38.44% |

All times are seconds summed over the 20 title streams. First blocks include setup and each title's first block. Actual build includes deferred document work throughout the stream. All requests includes actual build and the remaining work on new questions, with shared model startup separate. Scores are equal-weight means of the 19 eligible titles containing 1,861 aligned requests. Controls that share a complete index are charged its full preparation cost. Each on-demand policy pays for every vector it builds. Model order was randomized within each book and the CPU ran other analyses concurrently. The paired 95% intervals resample title labels, treating the two overlapping labels as separate for time.

[Plan](../BUILD_SERVICE.md) · [Measured deployment](../results/build_live_test.csv) · [Paired uncertainty](../results/build_live_test_diff.csv) · [Costs by book](../results/build_live_test_books.csv) · [Costs by batch](../results/build_live_test_blocks.csv) · [Components](../results/build_live_test_parts.csv) · [Initialization](../results/build_live_test_startup.csv)

**One encoder.** The 256-proposal rule also pays for calibration passages. It built representations for 45,511 of 92,372 paragraphs. Those were relatively long passages, so this still required 4.23 of 5.41 million token vectors. It reached the same three aggregate completion rates as the full single-encoder service with a **1.26× speedup** [1.16, 1.35], with a 1.72× ratio for the first blocks [1.47, 1.97]. The equality here concerns benchmark scores, not identity of every ranking. The full-index local shortlist spent less on new requests alone, so a cost advantage for a much longer stream is uncertain. The predicted-upside rule built 51,176 paragraphs and ran 4.79% longer than the uniform choice.

**Two encoders.** The 256-proposal policy was 2.28× faster [2.12, 2.42] than building both indexes. It lost 1.80 percentage points at eight [−2.97, −0.69], 0.53 at 32 [−1.32, +0.34] and 1.06 at 1,024 words [−2.04, −0.06]. The one-point criterion failed. The cheaper 32-proposal policy also lost almost two points at 32 against the full single-encoder system. On-demand work can improve an infrequently used index. These streams contain far fewer than 10,000 fresh questions per book.
