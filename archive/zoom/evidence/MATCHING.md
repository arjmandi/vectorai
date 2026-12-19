# Can we credit the differential equation for a better compact memory?

[Decision review](../../REVIEW.md) · [Test design](../MATCHING.md) · [Storage correction](../MATCHING-STORAGE.md) · [Four original novels](RAYS.md) · [Earlier two](TANGENTS.md)

**There is a narrow positive result for how we train the memory.** At ordinary query strength the best derivative fit had 4.55% relative error, beating 5.78% for the strongest of the new published-method adaptations. A direct fit we already had reached **3.08%** with the same storage. A derivative fit won across the 72 same-size choices only for a mixture of ordinary and artificially amplified queries. Every winning record was read by direct evaluation. These results concern a specific attention operation, with no evidence of an advantage from generating a grid at read time.

## What was the competitor?

We kept four whole novels, 537,196 positions and 12 heads, with each position encoded locally. Each of 406 questions supplied the same MiniLM projections against **all four** titles. We computed the unmasked attention responses for 10,912 question-token rows at ordinary and double strength. That is [140,685,186,048 query-key scores](../results/matching_read.csv) in a complete pass. Two passes reproduced the same tensors. The largest deviation from the archived overlapping results was below $2\times10^{-12}$.

* For [Attention Matching](https://proceedings.mlr.press/v306/zweiger26a.html) we ran the [released implementation](https://github.com/adamzweiger/compaction/tree/2020f6d37940fe013e7e7f1ebf409e5d107c5670) of selection by root mean square attention, fitting the key weights and values. In [24 checks](../results/matching_parity.csv) against the tiled adaptation, every selected set agreed. Within-set order differed in seven cases by two or four slots. Held and order-controlled response and log-mass deviations were zero. These tests use all source positions with 256 calibration rows, or 4,096 positions with 4,096 calibration rows. The large run uses the tiled adaptation and the authors' multiplier solver. The paper also describes orthogonal matching pursuit, outside this comparison.
* We implemented [KV-Surgeon, Algorithm 1 and Appendix B](https://arxiv.org/pdf/2610.25933#page=20), including the denominator floor, the deletion groups, compensation and the final fit on unnormalized exponential columns. This is a local implementation. We retained the stated numerical rules and separately tried stronger value fits. [Selector and conditioning tests](../tests/test_matching.py)
* Every eligible record has **399,360 coefficient bytes per book**, either 256 keys per head with 16-bit components or 128 keys with 32-bit components. Each key has 32 coordinates, one log multiplier and 32 value coordinates. The original mixed-layout comparator takes two more bytes on one title. It remains in the tables but outside this equal-size comparison. The count excludes a common model, reader, file overhead, scratch buffers and any source used for exact words. These are storage results for one virtual layer.
* We allowed up to 4,096 teacher-value products per head, trained on directions from *The Call of the Wild* and validated with directions from *Through the Looking-Glass*. We tried balanced and ordinary-only calibration. The published recipes and searches over refits are separate. Validation picked settings within each search by joint error or by one strength. The best **among** resulting records below uses the familiar evaluation panel. This gives an exploratory comparison, without a new held-out winner. Costs differ for fitting, search, validation and implementation. [Original and adapted fits](../results/matching_fit.csv) · [BF16 checks](../results/matching_storage.csv) · [Computation](../results/matching_costs.csv)

## The attribution changes with the comparison

Smaller percentage is better. Entries in the first two rows select separately by column. Each subsequent row is one record evaluated twice.

| Relative response error | Ordinary | Doubled |
|---|---:|---:|
| Best complete published recipe in this test | 6.04% | 17.34% |
| Best including our refits of the two published selectors | 5.78% | 16.00% |
| Original validation-selected derivative reader | 5.62% | 14.45% |
| Original validation-selected direct reader at 256 keys | 7.08% | **13.37%** |
| Fixed derivative training at strengths 1 and 1.5 | 4.55% | 14.76% |
| Fixed training on 4,096 ordinary directions | **3.08%** | 24.98% |

[All reader scores](../results/matching_scores.csv) · [Fitted head choices](../results/matching_winner.csv) · [Membership in each comparison](../src/matching_score.py)

The **original selected derivative** reader beat the strongest new adaptation by +0.165 percentage points [0.132, 0.199] at ordinary strength and +1.553 [1.445, 1.664] at double strength. The best direct writer in the larger local comparison still beat the best derivative at each endpoint. At ordinary strength the best derivative's deficit was 1.471 points [1.453, 1.491]. At double strength it was 1.080 [1.034, 1.126]. The original comparison remains accurate for the two named selectors. It would be misleading to drop the ordinary-only fit when estimating the benefit for ordinary traffic.

## Exactly when do derivatives help in this panel?

For a record $r$ write $A_r,B_r$ for summed squared errors at the two strengths, and $U,V$ for reference energies. Let $p$ be the fraction of complete requests drawn from the doubled distribution in a mixture with the same questions at both strengths. The pooled relative error is

$$
E_r(p) = \sqrt{\frac{(1-p) A_r+p B_r}{(1-p)U+pV}}.
$$

The denominator is positive and common to all records. Thus two records can switch order only at the intersection of their linear numerators or tie everywhere. We [intersected the inequalities](../src/matching_score.py) using rational arithmetic on the recorded floating-point totals. This locates every winner for this **two-distribution mixture**. It does not interpolate query strength, average percentages, or prove that this distribution occurs in use.

| Target | Ordinary-only writer wins below | Fixed derivative wins between | Direct endpoint writer wins above |
|---|---:|---:|---:|
| Attention response | 0.809% | 0.809% to 18.096% | 18.096% |
| Difference between books on the same query | 1.502% | 1.502% to 23.868% | 23.868% |

At the exact boundaries the adjacent choices tie. Positive differences below favor derivatives. The intervals use 20,000 paired within-title question resamples, selecting the strongest reader in **both** groups again each time. The 10,000 additional block draws vary which of the four titles supply questions. All four target memories remain present in both analyses. These are pointwise intervals on a reused panel. They do not address fitting variation or multiple historical searches.

| Doubled requests | Best of 10 derivative records | Best of 62 direct records | Gain in points | 95% interval by question | By question title |
|---:|---:|---:|---:|---:|---:|
| 0% | 4.55% | 3.08% | −1.471 | [−1.491, −1.453] | [−1.520, −1.424] |
| 1% | 5.22% | 5.46% | +0.243 | [+0.215, +0.270] | [+0.193, +0.288] |
| 5% | 7.11% | 8.15% | +1.040 | [+1.028, +1.052] | [+1.011, +1.065] |
| 10% | 8.64% | 9.23% | +0.593 | [+0.565, +0.622] | [+0.551, +0.634] |
| 18% | 10.24% | 10.24% | +0.005 | [−0.027, +0.038] | [−0.039, +0.040] |
| 20% | 10.54% | 10.44% | −0.100 | [−0.133, −0.066] | [−0.143, −0.066] |
| 100% | 14.45% | 13.37% | −1.080 | [−1.126, −1.034] | [−1.152, −1.005] |

[Every crossover](../results/matching_frontier.csv) · [348 paired contrasts including adjusted intervals](../results/matching_effects.csv) · [Numerical test cases](../tests/test_matching_score.py)

## Why the refits mattered

The published methods operated under different compression regimes. Here 256 retained keys cover only 0.17% to 0.22% of a novel's positions. With a multiplier cap of 20, their maximum possible mass at a zero query is 5,120. Even the shortest full source has 114,099 positions. The same issue arises with the nearby cap $\exp(3)$. A common log offset restores the zero-query total without changing normalized responses in exact arithmetic. It does not repair how mass changes with the query.

There is also a separate numerical failure. When two keys coincide, their columns in the probability matrix are proportional for **every** query, with ratio $\exp(b_i-b_j)$. Opposite, appropriately scaled changes in the two values leave the fitted response unchanged. Least squares cannot identify the two values separately. Rounding enormous cancelling coefficients can destroy an otherwise reasonable response.

| Condition in the 384 unregularized fits | Fits | Peak above 65,504 |
|---|---:|---:|
| All selected keys distinct | 350 | 0 |
| At least one duplicated key | 34 | 32 |

The largest value magnitude was about $5.0\times10^{35}$. Adding $\lambda I$ with $\lambda=10^{-6}\operatorname{tr}(P^\top P)/m$ for $m$ retained columns makes the regularized system positive definite because $P$ is nonzero. Fitting the residual against the original selected values in FP64 reduced the observed maximum to **721.61**. This changes the estimator. Increasing the exponent range alone makes storage possible but can leave huge response error. The original eight incomplete FP16 policies remain visible. Across the 8,448 initial candidate fits, 238 were unrepresentable, including 192 from a separate wide relative fit. [Failure inventory](../results/matching_inventory.csv) · [Conditioning by head](../results/matching_rank.csv) · [Grouped totals](../results/matching_rank_groups.csv) · [Adjustment details](../results/matching_numerics.csv)

## What would the reader have learned?

The full attention mass selected *This Side of Paradise* on every question. The three winning equal-size records made the same first choice on all 406 questions at **both** strengths. Each found the correct book 77 times. A simple hidden-state centroid got 360 right and nearest paragraph got 390. [All title decisions by method](../results/matching_origins.csv)

That title score uses log mass, not the full response vector. It is a counterexample to treating faithfulness to this score as understanding. It cannot establish that the remaining coordinates are useless. A decision about the original proposal needs a distinction which survives in the stored representation, a reader capable of using it, and an advantage for solving over reading the same representation directly. None of the numerical gains above supplies all three.
