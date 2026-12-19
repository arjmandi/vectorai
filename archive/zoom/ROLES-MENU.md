# Can we distinguish recovering a source from repeating a clue?

**16 December 2026 in Berlin.** [Scientific question](ROLES.md) · [Frozen rankers](ROLES-FIT.md) · [Inputs and credits](ROLES-SOURCES.md)

Before assessing the new rankings on development books, fix the following decision and grade. Use the existing static pair score, the matched refit and all 12 new combinations of four writers and three feature sets. Keep **faces_relative**, the winner-trained encoder with the full set of relative features, as the primary model regardless of other scores. All index and question roles in the inexpensive reader must come from this same student. This stage uses no additional paired neural review.

## Which addresses count?

For each request, $h$ is the number of sources needed and $k$ is how many are in the fixed set of 512 address proposals. Use the empirical joint histogram of $(h,k)$ among the uniquely located **training** requests as a common prior. Marginalize it at serving time. Do not use the true counts or the location of a target at serving time. Use graded sources by their identity, allowing alternative matching locations in the evaluation. The conditional likelihood comparison only uses uniquely located targets with distinct addresses. Include cases with zero survivors at zero negative log likelihood. Show the multi-survivor comparison separately.

The outcome of interest is the whole supporting set under 1,024 words. The development selection score is completion plus half coverage by question, averaged within each eligible book, then averaged across books. Never use a price or a term count to change paragraph boundaries. One retained paragraph cannot appear twice.

## Convert the votes to a probability law

The 32 question positions include markers and may include expansion masks. The visible content positions determine four Gaussian-weighted groups centered at eighths 1, 3, 5 and 7 along the question, with kernel $\exp(-32d^2)$ and weights summing to one in each group. Standardize the best token response for each direction across the 512 candidates, limit the standard deviation from below by 0.008, and clip to $[-4,6]$. A weighted sum gives $v_{ir}$ for each passage $i$ and role $r$. For logit $u_i$ use

$$
 W_{ir}=\exp((u_i-\max_j u_j)/T)
 \frac{4\exp(\beta v_{ir})}{\sum_{s=1}^4\exp(\beta v_{is})}.
$$

With this normalization, specialisation cannot by itself help a single-survivor query at fixed $T$. To remove role alignment while preserving the four values, independently rotate each address's four entries by a deterministic hash of its integer address. The hash is fixed in [the policy](src/role_policy.py). A rotation common to every address would preserve the entire law and would be an ineffective control.

For the primary judge select $T$ in 0.65, 0.85, 1, 1.25, 1.6, 2 and $\beta$ in 0.25, 0.5, 1, 2, 4 by **minimum conditional set log loss** averaged by book. Use the same rule with $\beta=0$ and its own temperature for the exchangeable model. Break ties by smaller $\beta$, then smaller $T$. Fix the broken alignment to the selected positive $\beta$ and its temperature. Also retain a tied-role model at that same temperature to isolate differences in calibration. The scalar-score controls for all other judges require no choice of temperature or assignment model.

## Purchase and compare

1. **Plain.** Rank the logit minus a multiple of $\log(\exp(c_i/1024)-1)$ where $c_i$ is the word count. Use this control for every ranker. At fixed rank use the unadjusted logit.
2. **Marginal.** Rank the predicted fraction of the solution attributable to an address. This is the partial-credit derivative of the full partition sum.
3. **Share.** Divide each hypothetical completion equally among its contributing addresses. Add half the marginal partial credit. This gives a fixed allocation of all potential reward. It also gives an upper bound on the predicted reward of any display.
4. **Dynamic.** Buy the largest predicted improvement in completion plus half coverage. Recompute the four coefficients affected by a purchase. The expected benefit of another source may increase as other sources are found. There is no presumption of optimality for this greedy rule.

For each of the last three rules divide credit by $(\exp(c_i/1024)-1)^p$ at purchase. For every rule independently select the price or logit multiple $p$ from 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5 using the single 1,024-word selection score. Break ties by lower price. Charge only for complete paragraphs that fit. After each decision, continue with the best affordable candidate. For each nested stage retain earlier selections and permit previously oversized paragraphs again. Use no price for the independent rank task. At equal scores use the earliest position among the original 512. Evaluate all three posterior rules with the selected law and each of the three assignment controls. Distinguish the effect of solving an equation, the effect of recovering more useful evidence and the cost of the new features.

## Paired analyses

For the primary panel use paired resampling of the 19 eligible editions, 20,000 draws, with ordinary 95% and Bonferroni-adjusted intervals. The single **18-contrast** family is

* Two differences in conditional set log loss, primary minus exchangeable and broken.
* Five differences each for completion and partial coverage, comparing the primary dynamic output to the dynamic exchangeable and broken models, to plain, and to its own marginal and share controls.
* Six changes in completion for plain with all primary features versus plain with the same encoder's mean alone, its local measurements, vector-regression relative features, static relative features, original relative features and the previous static pair model.

All 18 use the selected settings, independent of which rule did best. Treat other metrics, including the fixed-temperature control, as diagnostic. Report the 480 four-source requests, source coverage, isolated 1,024-word and nested readings separately. Also report all mapped questions, and all 1,953 requests including the overlapping edition with one cluster per work and every unlocated target treated as missed. These results address evidence recovery under the chosen source map. They do not measure free-form answer quality.
