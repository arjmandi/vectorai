# Can we buy only the evidence that would change a reading decision?

There are two prices. A person can read **1,024 words**. The machine can ask a 400M model to review some of the first 32 candidate paragraphs. Use at most a quarter of the corresponding unpadded model input tokens in each arriving block of 32 questions or its shorter remainder. A long passage with an uncertain relevance score can be a poor use of reviewer tokens if no change of score would put it on the page.

**Result.** With 24.99% of the tokens, a follow-up reader recovered all marked evidence on 42.04% of requests versus 42.91% for its full counterpart. The respective shares of evidence found were 66.93% and 67.61%. Both observed losses are below one percentage point. The paired intervals allow larger losses, so the one-point condition is unproven. There was also no reliable completion gain over a strong, simpler adaptive rule at the same allowance.

## 1. Science · Compute the value of a decision changing

Imagine removing paragraph $i$. Compute the best display without it and the best remaining display when its length has been reserved. Their difference $d_i$ is the amount the paragraph has to earn to appear. Let $p_i$ be its probability before review, $r$ the possible revised probability and $w$ the forecast distribution of review responses. Define

$$
H_i(t)=E_w[(r-t)_+]-(p_i-t)_+ .
$$

When the forecast is coherent, $E_w r=p_i$. Convexity makes $H_i$ nonnegative. It is zero when no possible reply crosses the cutoff. Its derivative almost everywhere is the current above-threshold indicator minus the chance of being above the threshold after review. Moving the reading limit changes which part of this curve matters.

Under the independent binary evidence model and a single observation, $H_i(d_i)$ gives the exact expected increase in the number of sources recovered. For completion, use additive values $-\log(1-p)$, threshold $1-\exp(-d_i)$ and a multiplier for the probability of covering the other addresses. [Section 114](../THEORY.md#114-how-much-is-one-more-judgment-worth-inside-a-fixed-reading-budget) derives both rules, including infeasible lengths and a cancellation-free calculation. The results are conditional on the model. Real sources are dependent, the proposal list is incomplete, the signal is fitted, and a batch of high-value individual observations need not form a jointly optimal purchase.

The [experiment](../REVIEW-WORDS.md) retains 512 proposals, the same source alignments and every charged request from the [word study](FRAGMENTS.md). The response channel was fitted on 52,256 training pairs, including 2,632 positive marks, using out-of-fold inputs. Before choosing a review, only its price, cheap features and fitted signal distribution are visible. A second round can use real purchased replies. The displayed screen can use a learned continuous update, which differs from the discrete one-step model.

## 2. Architecture · The missing reviews change other scores too

The first design only updates positions where it has a new judgment. It chooses the completion value in one round on validation. In this table, the two full readers have different feature sets. The stronger one uses statistics over all 32 reviews.

| Policy | Input tokens | Mean reviews | Complete | Evidence fraction |
|---|---:|---:|---:|---:|
| Unreviewed, best independent screen | 0 | 0 | 40.89% | 65.27% |
| Simple rank, quarter allowance | 2,842,434 | 8.55 | 41.73% | 66.15% |
| **Local update, completion value** | **2,842,334** | **8.62** | **41.96%** | **66.59%** |
| Local reader with every review | 11,372,671 | 32 | 41.78% | 66.70% |
| Earlier full reader with relative features | 11,372,671 | 32 | 42.83% | 67.57% |

All 1,953 requests are charged. We score the 1,861-request primary panel with equal weight on 19 titles. The local rule gains 1.07 points [0.24, 1.95] in completion and 1.32 [0.89, 1.79] in fraction against its unreviewed comparison. Against simple rank, the changes are +0.23 [-0.49, 1.00] and +0.44 [0.11, 0.79]. Against the stronger earlier full reader it loses 0.87 points [-0.12, 1.88] and 0.98 [0.22, 1.70].

The first static comparison used raw gain for `change_fixed`. The [follow-up](../CONDITIONAL.md) also implements the intended ratio of gain to input price as `rate_fixed`. The two controls remain separate in the results. At this stage the first design led the best hindsight mixture across 56 fixed alternatives by 0.34 points [-0.19, 0.59] on completion and 0.40 [0.001, 0.62] on fraction. The larger comparison below is the more informative one.

[Decision protocol](../BID-DECISIONS.md) · [Choices](../output/bid-selection.json) · [Scores](../results/bid_test.csv) · [Paired uncertainty](../results/bid_test_diff.csv) · [Initial mixture comparison](../results/bid_test_hull.csv)

### Can the stronger teacher work with missing inputs?

For a full prediction $F$ and the evidence already paid for, the conditional mean of $F$ is its best squared-error approximation under the assumed law. It also recovers the true conditional probability if the teacher is calibrated in the stronger sense specified in [§115](../THEORY.md#115-returning-the-predictions-of-a-more-informed-reader). Substituting mean input scores into a nonlinear model can change this result. A threshold tree can return zero at the mean input even when its mean output is one half.

The reader integrates missing replies over 16 scrambled Sobol points. It reuses the teacher's predictions outside the first 32 positions. A model using only local updates won an initial validation screen. The 50% teacher blend was 0.00016 behind on the joint score. The [second protocol](../CONDITIONAL-READOUT.md) retained both and the pure teacher, then selected a purchasing policy for each. The blend chose the count value with two rounds at the quarter limit. This is exploratory follow-up on a reused panel.

| Blend display and purchases | Tokens | Mean reviews | No purchase | Complete | Evidence fraction |
|---|---:|---:|---:|---:|---:|
| None | 0 | 0 | 100% | 40.74% | 64.96% |
| 1/16, selected | 710,026 | 2.04 | 44.91% | 41.49% | 66.03% |
| 1/8, selected | 1,420,659 | 4.11 | 30.16% | 41.96% | 66.57% |
| Fixed eight, gain per token | 2,687,717 | 8.00 | 0% | 41.78% | 66.43% |
| 1/4, simple price heuristic | 2,842,529 | 8.50 | 19.56% | 42.02% | 66.60% |
| **1/4, selected** | **2,842,463** | **8.44** | **8.60%** | **42.04%** | **66.93%** |
| 1/2, selected | 5,685,667 | 16.83 | 0% | 42.41% | 67.16% |
| All | 11,372,671 | 32.00 | 0% | 42.91% | 67.61% |

The same review mask scored 41.83% complete with the local update, 41.40% with the pure teacher and 42.04% with the blend. The blend changes the display rule along with the score model. Its completion gain over local is 0.21 points [-0.28, 0.72]. Its gain over the pure teacher is 0.64 [0.16, 1.10]. The original one-round purchase mask applied to the blend reached 42.36% and 67.08%, a useful post hoc alternative.

| Quarter blend minus comparator | Complete, points | Evidence fraction, points |
|---|---:|---:|
| Its full counterpart | -0.87 [-1.55, -0.26] | -0.69 [-1.17, -0.23] |
| Earlier full fragment reader | -0.78 [-1.66, -0.07] | -0.64 [-1.25, -0.01] |
| Earlier 400M reader before fragments | +0.40 [-0.42, 1.11] | +0.61 [0.06, 1.16] |
| No purchases with the blend | +1.30 [0.53, 2.06] | +1.96 [1.41, 2.52] |
| Simple price heuristic | +0.02 [-0.65, 0.71] | +0.33 [-0.22, 0.84] |
| Fixed eight, gain per token | +0.27 [-0.47, 0.87] | +0.50 [0.19, 0.82] |
| Best hindsight mixture across 130 fixed strategies | +0.23 [-0.59, 0.44] | +0.44 [-0.06, 0.65] |

The last comparison interpolates between fixed budgets at the measured cost and reselects competitors in each resample. It mixes eight and twelve reviews here. On four-source questions the blend reaches only 3.51% complete at the quarter limit and 4.20% with all reviews. The arithmetic work saving is meaningful. A speed claim additionally requires running the model and paying for source and query preparation.

**Numerical check.** With all replies present, the teacher replay changed zero displays. On a separate diagnostic using the one-round completion mask, the pure teacher's 16-point approximation differs from the 256-point reference by a mean 0.00427 in position probability, averaged by book. That changed 1,387 of 1,953 displays. The 64-point result differs by 0.00184 and changes 945. The 256-point comparison itself is approximate. This is a sensitivity check on that diagnostic policy, separate from the chosen two-round blend.

[Choices](../output/conditional-selection.json) · [Scores](../results/conditional_test.csv) · [Contrasts](../results/conditional_test_diff.csv) · [Stronger mixture](../results/conditional_test_hull.csv) · [Numerical audit](../results/conditional_test_work.csv)

## 3. Engineering · One optimization for every review price

For every possible review we need two optimal packing values excluding that address. A forward table and reverse sweep share the work. To shrink the common tail, process items by descending value, breaking ties by shorter length and then address. If an optimal solution includes the new address, there is a canonical optimum containing every earlier address of no greater length. Otherwise we could swap it for a better or earlier one. This yields a safe capacity floor for each update. [Section 116](../THEORY.md#116-sensitivity-for-every-paid-review-from-one-reduced-table) gives the proof, checkpoint strategy, stronger fractional bound and recursive alternative.

The clock covers 1,953 requests times two objectives, **124,992 prospective judgments**. It times the constrained values on already computed scores. Methods run in randomized order with three repetitions per title. Intervals pair by title, grouping the overlapping pair. Ratios divide the other time by the time with capacity floors.

| Method | Seconds | Ratio | Requests with different purchases before tie repair |
|---|---:|---:|---:|
| Independent exact solves | 23.735 | 38.74× [36.83, 40.70] | 2 |
| Original shared prefix and suffix | 1.162 | 1.90× [1.80, 2.00] | 0 |
| Recursive sharing | 0.985 | 1.61× [1.53, 1.69] | 2 |
| Recursive sharing with pruning | 0.684 | 1.12× [1.09, 1.15] | 2 |
| Checkpointed capacity floors | 0.636 | 1.04× [1.03, 1.05] | 0 |
| **Capacity floors** | **0.613** | **1.00×** | **0** |
| Intersection of price bounds | 0.613 | 1.00× [0.93, 1.08] | 0 |
| Fractional approximation | 0.146 | 0.24× [0.23, 0.25] | 2,645 |

There is a tie for practical speed between the two strongest exact reductions here. Checkpointing lowers the peak table from 33,825 to 12,300 entries. On 65,536 synthetic addresses with 32 reviews a compact intersection needed only 2,256 peak entries and took 5.11 ms. With 4,096 reviewable addresses and no shared tail, direct item updates were fastest among the tested exact methods. On tied weights and small capacities the simple sweeps can win. The [stress results](../results/tolerance_stress.csv) cover seven regimes.

**What caused those two changed purchases?** Every exact variant agreed to within $7.11\times 10^{-15}$ on objectives and $1.39\times 10^{-15}$ on gain. In two requests, equal-length paragraphs with identical utilities had slightly different continuation values because additions occurred in a different order. The [symmetry repair](../THEORY.md#123-a-tie-policy-that-respects-the-symmetry-of-a-review) uses the first representative of each exactly identical cost and utility pair while retaining individual reply distributions and fees. All 13 exact variants then agreed on all 3,906 purchase masks. The repair changed two of the original reference decisions and zero tokens. It did not erase any fractional discrepancies. The additional representative setup and restoration for the capacity-floor method took about 0.014 s in a separate pass. This post hoc audit leaves all originally reported quality runs intact.

[Comparison to earlier knapsack algorithms](../SENSITIVITY.md) · [Optimization clock](../results/tolerance_test.csv) · [Ratios](../results/tolerance_test_diff.csv) · [Tie audit](../results/tolerance_ties.csv) · [Reproduction, R](../REPRODUCE.md)

## A live 1,024-word service

The [independent timing exercise](../WORDS-SERVICE.md) issued only actual purchases at every step and returned text. There were 1,953 requests in 68 arrival blocks over 20 books. The quality set consisted of the 1,861 questions with all references located, after excluding title 37. All methods paid 2,679.29 s to prepare the edition, displayed separately. Warm totals include a further 157.56 s of shared query work. These are measurements of a staged workload on one machine.

| Decision | Paid pairs per question | Warm s | With preparation s | Complete | Coverage |
|---|---:|---:|---:|---:|---:|
| No reread | 0 | 161.80 | 2,841.09 | 40.89% | 65.24% |
| Eight fixed | 8 | 721.84 | 3,401.13 | 41.60% | 66.39% |
| Earlier purchase | 8.61 | 744.95 | 3,424.24 | 41.84% | 66.49% |
| Two waves, quarter | 8.41 | 773.30 | 3,452.59 | 42.18% | 66.94% |
| All 32 | 32 | 2,349.74 | 5,029.03 | 42.90% | 67.54% |

The quarter method spent 24.994% of the full unpadded input tokens. It saved a factor **3.04** [2.94, 3.12] in warm service and **1.46** [1.35, 1.59] at first use. Completion lost 0.73 points [0.31, 1.18] and coverage 0.60 [0.25, 0.98] against the full run. Against eight fixed, it gained **0.58** points [0.29, 0.90] in completion and **0.56** [0.31, 0.81] in coverage. It used more tokens and 51.46 more seconds. Its 0.33-point improvement over the earlier allocator has an interval crossing zero [−0.38, 1.06]. On the four-source slice the quarter service found all required sources in just 3.40% of cases. This explains why a fast overview alone is a poor stopping criterion for long arguments.

[Live results](../results/words_live_test.csv) · [Paired title intervals](../results/words_live_test_diff.csv) · [The broader allocation problem](ALLOTMENT.md)
