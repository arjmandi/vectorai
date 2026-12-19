# Can training on whole sequences of excerpts improve a summary?

[Design](../HICKORY.md) · [Fitting rules](../HICKORY-FIT.md) · [Proof](../THEORY.md#858-an-error-that-cannot-change-a-choice-of-excerpts) · [Previous direct method](LADDER.md) · [Previous interval method](SUBVIEW.md)

## The reader's choice is a path

Suppose one opening sentence can grow into just one paragraph. Another can grow into a hundred. Choosing uniformly among complete expansions shows the second sentence a hundred times more often. Yet the first might express the author's main result. A good training distribution should give a rare expansion enough influence to learn from it. Its rarity alone does not make it the right answer.

A vertex is a possible source excerpt at a given length. A link means we can expand one excerpt into another while keeping the earlier words. A complete reading path has one excerpt at each level. The reader adds the predicted scores and chooses the highest-scoring path. We try two changes.

1. **Measure differences that affect actual decisions.** The short excerpt could be overvalued by five points and the only paragraph it can lead to undervalued by five. That mistake can leave the relative ranking of all paths unchanged. Ordinary regression still penalizes both errors. The joint loss takes half the variance of the total error along a random legal path. It ignores exactly the errors that leave every possible comparison unchanged. An independent control keeps the same marginal probabilities at each level while ignoring which expansions go together.
2. **Protect rare comparisons.** A small average error is poor protection for a path seen very rarely. Use the worst statistical leverage divided by the rank of the additive score space. This ratio is at least one. A ratio close to one limits the largest possible error in predicting a path score for a given average squared error. The theorem is about the scoring model. The useful test is whether reading the chosen excerpts gives a better account of the paper.

## Where the equation helps

The law of a random path is the state of a differential equation. Its rate of change is its current probability times the excess of its leverage over the average, expressed as a fraction of that average. This increases the information determinant. At the optimum the largest leverage equals the rank. Equalizing leverage distributes statistical coverage, even when some vertices have more possible continuations than others.

We proved [a way to compute this on adjacent pairs](../THEORY.md#859-a-maximum-determinant-completion-that-is-a-distribution-over-legal-paths). Holding the pair frequencies fixed, completing the distribution with Markov transitions attains the largest determinant. Treat each pair probability as an electrical conductance. Adding the corresponding effective resistances along a path and subtracting one reciprocal probability for each interior vertex gives its exact leverage. A forward and backward calculation gives the average for every edge. The finite update multiplies path probabilities by leverage divided by rank, then reconstructs the Markov distribution from its new pairs. The determinant cannot decrease in exact arithmetic.

This removes the need to list every reading path. For fixed width the work per numerical step grows linearly with the number of levels. The local matrix solves can still be expensive at large width. A ratio $r$ certifies determinant efficiency of at least $1/r$ after taking the root by rank.

## Check the calculation first

On [512 small graphs](../results/hickory_check.csv), we enumerated all 9,448 paths and used a separate independent basis. The largest scaled discrepancy in the complete-path leverage was $2.41\times10^{-14}$. The change in log determinant agreed to $5.69\times10^{-14}$ absolute error. The gradient agreed with direct enumeration to $3.97\times10^{-15}$ and the finite-difference discrepancy stayed below $2.87\times10^{-10}$. The largest decrease on Markov completion was $1.78\times10^{-15}$, at the level of roundoff.

The [article menus](../results/hickory_design_summary.csv) contained 138,158 candidate excerpts and 978,811 possible sequences across 1,647 manuscripts. The information design used no reference scores. Each paper's menu had between 73 and 2,732 paths.

| Updates | Median ratio on 1,263 fitting papers | Worst | Under 1.10 | Median on 384 selection papers | Worst | Under 1.10 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6.933 | 33.317 | 0 | 7.293 | 33.103 | 0 |
| 1 | 1.291 | 1.645 | 12 | 1.290 | 1.597 | 6 |
| 2 | 1.150 | 1.334 | 195 | 1.151 | 1.287 | 59 |
| 4 | 1.064 | 1.138 | 1,163 | 1.065 | 1.139 | 357 |
| 8 | 1.025 | 1.064 | 1,263 | 1.025 | 1.058 | 384 |
| 16 | 1.009 | 1.030 | 1,263 | 1.009 | 1.029 | 384 |

The ratio improved for all 1,647 papers. On the fitting set the median reduction factor after 16 steps was 6.87, above the target of two. It at least halved the ratio on 1,251 of the 1,263 individual papers. Every article in both sets crossed the 1.10 target by step eight. The worst final design still had at least 97.12% determinant efficiency. This meets the numerical target.

The [largest synthetic graph](../results/hickory_scale.csv) had **2,048 levels with 32 choices each**, 65,536 vertices and 287,307 live links. It admitted about $9.32\times10^{1313}$ legal paths. One set of rectangular pair tables occupied 16,769,024 bytes. This excludes workspaces, the graph and any text. Initial construction took 0.34 seconds. Measuring the initial law and 16 updates took another 6.22 seconds. The ratio moved only from 3.534 to 3.329. The determinant method that worked on three-level manuscripts had a serious step-size problem at depth. A [second test](JUNIPER.md) tackles that problem while leaving the first text comparison unchanged.

## Does that change the selected text for the better?

We [fit nine models](../results/hickory_fit.csv) on the same 106,131 views across 1,263 papers. Exactly 98,584 views could occur on complete paths. We optimized a [menu of 945 settings](../results/hickory_selection.csv) on the other 384 papers. The [chosen primary](../output/hickory-choice.json) equally weighted the existing direct score and 96 rounds of the new joint fit with the 16-step design. The independent alternative selected uniform path probabilities, 384 rounds and a 75% weight on the earlier projection. Ordinary regression chose the 16-step law, 192 rounds and a 75% weight on the direct score. We fixed the decisions and reproduced them on all 2,139 familiar papers before grading.

Each number below is ordered word overlap with a different reference for that size, on a scale from 0 to 100. Read **down** one column to compare forecasts. A change across one row is not a gain or loss on a fixed question. These budgets cap the display. The primary actually used 16.8, 103.9 and 203.6 words on average on the main papers.

| Selection on 1,044 main papers | Up to 48 words | Up to 112 | Up to 224 | Mean | Primary minus this mean, adjusted 95% interval |
|---|---:|---:|---:|---:|---|
| Joint loss and determinant weights | 30.70 | 41.65 | 25.55 | **32.63** | — |
| Independent loss, selected | 30.79 | 41.67 | 25.66 | 32.71 | −0.07 [−0.23, +0.08] |
| Regression, selected | 30.91 | 41.50 | 25.52 | 32.65 | −0.01 [−0.18, +0.15] |
| Earlier direct forecast | 30.84 | 41.53 | 25.59 | 32.65 | −0.02 [−0.18, +0.13] |
| Earlier projection | 30.81 | 41.69 | 25.67 | 32.72 | −0.09 [−0.25, +0.07] |
| Earlier interval field | 30.81 | 41.56 | 25.66 | 32.68 | −0.05 [−0.23, +0.13] |
| Unrestricted joint selection | 30.89 | 41.68 | 25.63 | 32.73 | Secondary |
| Earlier interval control | 30.95 | 41.35 | 25.64 | 32.65 | Secondary |
| Primary allowed to replace words | 30.91 | 42.50 | 25.84 | 33.08 | Secondary |
| Best compatible choices given the references | 40.28 | 43.22 | 26.69 | 36.73 | Uses the key |
| Best independent choices given the references | 41.21 | 45.25 | 28.25 | 38.24 | Uses the key |

**The primary test failed on all five comparisons.** With 10,000 paired paper resamples, all five simultaneous intervals contain zero. None of the five differences was positive across all three widths. The unrestricted joint alternative scored well, but it used a score-based prior instead of the determinant weights, and the difference from the earlier projection was only 0.006 points. See [all scores](../results/hickory_summary.csv) and [paired differences, wins and losses](../results/hickory_difference.csv).

Holding the settings of the primary fixed and changing **only** the law back to uniform changed the selection on 611 papers but reduced mean overlap by just 0.0008 points. Keeping the same law, settings and inputs but training on independent errors raised the mean by 0.014 points. The nominal interval for joint minus independent was [−0.120, +0.092]. A better bound on uncommon errors can matter little when they have small effects on which quotation wins.

| Panel | Joint primary | Independent | Regression | Earlier projection | Earlier interval field | Unrestricted joint | Best legal with key |
|---|---:|---:|---:|---:|---:|---:|---:|
| 176 transfer papers | 32.29 | 32.45 | 32.54 | 32.36 | 32.46 | 32.64 | 37.09 |
| 919 other papers | 29.69 | 29.75 | 29.66 | 29.72 | 29.80 | 29.76 | 34.04 |

The primary lost no source words. Independently reselecting at each width with the same primary scores raised mean overlap on all three sets. It lost 35,674 words across 979 main papers, 5,405 across 165 transfer papers and 30,874 across 854 others, counting both transitions. A reader who wants to **keep** the evidence already seen pays a measurable price. The 4.10-point main gap between the selected and best legal path still exceeds the 1.51-point gap between the best legal and best free choices. Improving the forecast inside the current menu could matter more than relaxing the guarantee.

## Independent check and scope

The [independent sentence encoder](../results/hickory_semantic_summary.csv) gave mean cosine similarity of 0.78239 for the primary, 0.78205 for the selected independent fit and 0.78259 for the older interval field on the 1,044. The first paired difference was +0.00034 [−0.00099, +0.00172] and the second was −0.00020 [−0.00159, +0.00120]. These are [secondary, nominal intervals](../results/hickory_semantic_difference.csv). The [recomputed controls](../results/hickory_embedding.csv) agreed with their earlier scores to within 0.00000025. Neither ordered overlap nor embedding similarity can verify whether a quotation fairly represents the author's claims.

Fitting the 16-step laws cost 7.52 seconds. Training the primary model through 384 rounds took 20.31 seconds. Training all nine took 189.79 seconds excluding the shared preparation. The [inference audit](../results/hickory_service.csv) included 177,624 views and 1,244,614 possible paths. Computing the new features for all views took 0.84 seconds, predicting with the 96-round joint model took 0.52, and choosing paths across the compared settings took 0.48. These separate component measurements omit earlier encoders and proposals, with other experiments running. They give no evidence of an end-to-end speedup.

[How to repeat the study](../REPRODUCE.md#jv-choose-a-distribution-on-paths-of-expanding-views) · [Decision audit](../experiments/hickory_select.py) · [Public results checker](../experiments/hickory_report.py)
