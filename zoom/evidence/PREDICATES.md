# Can we compile an article before the user asks a question?

[Scientific objective](../PREDICATES.md) · [Fitting](../FLOWS-FIT.md) · [Choice on training control](../PREDICATES-FIT.md) · [Main contrasts](../FLOWS-CONTRASTS.md) · [Equation](../THEORY.md#322-a-neural-gradient-field-along-each-direction-of-a-document) · [Reproduction](../REPRODUCE.md#by-a-single-article-field-for-34-properties)

**A qualified yes for 34 known properties.** The most complete test returned an answer, the sentences behind it and a list of claims stating who, what relation and what value. All three matched their references on **83.65% of 12,576 public questions**. Every quoted value expanded to its sentence and containing article. Its location, whether it was the correct value and whether the answer followed were measured separately. We cannot conclude that arbitrary relationships can be recovered from this representation.

## What connects the article to a differential equation?

A learned writer reads a source with no question and predicts targets $v_i$ and rates $r_i$ over its successive tokens. One coordinate of the hidden state follows

$$
\frac{dz}{ds}=r_i(v_i-z),\qquad z(0)=a.
$$

This is gradient descent on a quadratic potential during one token. The next token receives $v_i+(a-v_i)e^{-r_i}$. Half the coordinates run in the opposite direction through the same text. Successive layers mix channels. The final layer predicts the beginning and end of possible quotations for each of the 34 relations observed during training. A question identifies the article and requested relation. A claim can lead to another article and a further property. Dates, names and sets of values are combined by explicit operations. The book remains available to render the selected spans.

**What the new AI model did.** The [trained neural model](../src/flow_model.py) supplied the field coefficients. An image generator was unnecessary for this experiment. [The direct implementation](../native/flow_scan.cpp) uses the sigmoid gate obtained by solving the equation exactly. Learned forgetting and input-dependent recurrences have prior art in [QRNNs](https://arxiv.org/abs/1611.01576) and [selective state-space models](https://arxiv.org/abs/2312.00752). We tested the contribution of information traveling along the whole source and the contribution of numerical resolution separately.

## First isolate the writer

All methods receive the same proposed article graph and emit one highest-scored quotation per requested property. No matching prior quotation can be substituted in this comparison. The graph and parser still use training data. **Position** requires the correct source set and an exactly aligned phrase in the required role on each article. A training objective that identifies the sentence can still miss the exact words.

| On the April public development roster | Position | Answer EM | Sentence EM | Joint EM |
|---|---:|---:|---:|---:|
| Short-range, 64 units | 67.26 | 80.03 | 86.70 | 69.88 |
| Full flow, 64 | 68.98 | 81.61 | 88.24 | 71.88 |
| Short-range, 128 | 69.50 | 82.12 | 88.33 | 72.45 |
| Full flow, 128 | 70.88 | 82.90 | 89.43 | 73.91 |
| Six-layer attention trained on sentences | 13.41 | 43.34 | 90.58 | 13.34 |
| **Six-layer attention trained on spans** | **73.76** | **84.59** | **90.10** | **76.47** |

[All final checkpoints](../results/fact_apr_dev_final.csv) · [Same number of training passes](../results/fact_apr_dev_third.csv). The local control keeps the maps, width, depth and training schedule, but takes a target at a dilated offset in place of the accumulated state. The paired position advantage was **+1.72 points** [0.51, 2.75] at 64 and **+1.38** [0.50, 2.70] at 128. This is evidence for carrying information beyond a short neighborhood in a matched model. The six-layer attention reader was still stronger at locating the words.

## Then vary numerical resolution alone

Start with the exact same trained 64-unit model. Recalculate the state using the closed form of repeated implicit Euler steps. This experiment evaluates the result of a subdivision. It does not time thousands of sequential loops. The [state comparison](../results/fact_apr_dev_curve_flow64_4_states.csv) includes 3,588,371 paired start and end outputs. The [reading comparison](../results/fact_apr_dev_curve_flow64_4.csv) uses the same article choices without stored quotations.

| Steps per token | Root mean square score error | Questions with different quotes | Joint EM |
|---|---:|---:|---:|
| 1 | 0.4240 | 8.56% | 70.52 |
| 4 | 0.1239 | 2.56% | 71.75 |
| 16 | 0.0322 | 0.72% | 71.91 |
| 32 | 0.0162 | 0.34% | 71.94 |
| 256 | 0.00204 | 0.048% | 71.88 |
| 1,024 | 0.000510 | 0% | 71.88 |
| 4,096 | 0.000128 | 0% | 71.88 |
| Analytic exponential | 0.00000115 | 0% | 71.88 |
| Direct sigmoid | 0 by definition | 0% | 71.88 |

The zero changes at 1,024 and 4,096 are observed agreements on this workload. Exact subdivision preserves the gate algebraically. Increasing numerical resolution materially improved fidelity to the target **calculation**. It did not monotonically improve fidelity to the references. [Integrating uncertainty about the possible words](../results/fact_apr_dev_integral.csv) reached 71.49 joint EM, below the simple peak's 71.88. An earlier numerical exit for that integration made the same decisions as the full calculation in the recorded comparison.

## What higher semantic resolution can add

Retain a compatible prior quotation when available under the specified rule. Score candidate phrases and decide which objects belong on each article. When estimating lifespan, a single date will never suffice. When comparing a list of directors or occupations, the input to the operation has to be a set. We tested keeping a single reranked item against retaining multiple values. The [training recipe](../PREDICATES-SETS.md) is held fixed across the flow and local writers.

| Decoder with the 64-unit flow | Answer EM | Sentence EM | Claim EM | Joint EM | Nested |
|---|---:|---:|---:|---:|---:|
| One original choice for each field | 87.65 | 90.90 | 81.97 | 80.22 | 100% |
| One reranked choice | 88.18 | 91.46 | 84.66 | 82.82 | 100% |
| **Several values, quoted sentences** | **88.73** | **91.54** | **85.49** | **83.65** | **100%** |
| Several values, separately chosen sentences | 88.73 | 91.67 | 85.49 | 82.94 | 96.45% |
| Include both sets of sentences | 88.73 | 90.19 | 85.49 | 82.46 | 100% |

[Detailed results](../results/fact_apr_dev_sets.csv) · [Matched local](../results/fact_apr_dev_localsets.csv). The multi-value rule gained **0.83** joint points [0.30, 1.33] over one reranked value and **0.80** [0.23, 1.68] over local with the same multi-value rule. Its joint F1 was 87.15. The corresponding answer, support and claim F1 values were 91.35, 95.71 and 92.41. No claim may leave its original surface form at the stated character interval. Correctly locating one reference phrase per article is a stricter positional check in one respect, but weaker than producing the whole set of claims in another. The positional score was 80.75% for this reader.

Optimizing sentence support alone gave [91.67% exact](../results/fact_apr_dev_combine.csv) for the independent 64-unit selector versus 89.48% for the static selector and 88.98% for the previous sentence reader. The adjusted differences were +2.19 [1.09, 3.51] and +2.70 [1.44, 4.15]. The attention-based independent selector reached 92.46% exact and 96.22 F1. The original targets of **95% exact and 98 F1** are still unmet. Returning independently selected support can omit a sentence needed by a claim.

## What explains the high scores?

| Same multi-value reader, different information already available | Questions | Joint EM |
|---|---:|---:|
| Every aligned reference role has a compatible training observation | 3,266 | 99.63 |
| No aligned reference role has one | 4,804 | 78.29 |
| No reference source among the writer's aligned training inputs | 3,835 | 76.19 |
| At least one later sentence needed | 6,715 | 74.68 |
| At least one article lacks an unambiguous aligned phrase | 351 | 7.41 |

These are overlapping descriptions of the same population. The high-coverage group is especially easy. The [original dataset](https://aclanthology.org/2020.coling-main.580/) uses templates and supplied article pools. The operating point generated an average of 2.47 quotes per answer. Treating the earlier [December edition](../results/fact_dec_dev_sets.csv) as a sensitivity check gave 85.93% joint EM on the same roster. After [changing the question or the text](ALTER.md), the unmodified reader was substantially less reliable.

## Can one small reader decide when to hire another?

The previous experiment changes the number of claims. This one fixes a single-phrase output contract and prices the replacement of individual articles by the six-layer attention model. A matching earlier observation is fixed for both readers. The cheaper reader has to see the initial article. That charge is additional to the upgrade figures below. The 5% label is where prices were chosen on training data. It is not a test budget guarantee.

| Policy | Fraction of eligible additional tokens | Upgrades | Joint EM |
|---|---:|---:|---:|
| None | 0% | 0 | 79.29 |
| Confidence | 11.74% | 1,208 | 80.42 |
| Risk | 9.56% | 2,084 | 80.76 |
| **Joint decision** | **10.59%** | **1,638** | **81.06** |
| All | 100% | 14,565 | 81.63 |

[Actual bills](../results/fact_apr_dev_frontier.csv) · [Complete paired comparisons](../results/fact_apr_dev_complete_effects.csv) · [Static competitors](../results/fact_apr_dev_static_effects.csv). The joint policy gained **1.50** points [0.87, 2.33] over the best mixture of 64 fixed masks at the same actual charge, and **0.64** [0.27, 1.21] over the confidence policy. It lost **0.57** [−1.28, −0.09] relative to buying all upgrades. The mean met the one-point floor but the uncertainty allows a larger loss. Comparing the 81.06% result directly with 83.65% conflates the number of claims with where to spend more compute.

## External and independent checks

The reference implementation confirmed the selected methods to the precision displayed by the official scorer across **704 values** in two editions. See e.g. [April answers](../results/fact_apr_dev_sets_verified.csv), [writer controls](../results/fact_apr_dev_final_verified.csv), [prices](../results/fact_apr_dev_discount_verified.csv) and [older edition](../results/fact_dec_dev_sets_verified.csv). The April reference family uses nine planned two-sided contrasts, 5,000 resamples of 7,079 connected title groups and Bonferroni-adjusted intervals. One group holds 2,834 questions. Prior public development work makes the analysis exploratory.

[CRERC, Table 1](https://arxiv.org/pdf/2110.13472#page=6) reports 50.59 joint EM and 60.21 F1 in its development comparison. [Beam Retrieval, Table 3](https://aclanthology.org/2024.naacl-long.96.pdf#page=7) obtained 99.93 passage-set EM on development. The proposed titles here reached 99.55%. The [authors' private-test leaderboard](https://github.com/Alab-NII/2wikimultihop#leaderboard) lists 52.75 joint EM for NA-Reviewer and 95.87 support EM for Beam Retrieval, whose row has no joint entry. Private test, public development, edition, supervision and controls on training observations matter. This study makes no new private-test or general state-of-the-art claim.
