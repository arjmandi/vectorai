# Correcting a probability field improved its fit on every question. Did it locate better evidence?

**Only against a narrow comparison at 48 words.** Projection reduced the squared discrepancy in predicted containment for all 1,800 requests. It gave a small advantage over keeping inconsistent scores at 48 words. The reader still lost to the strongest allowed methods at all three widths. The hypothesis that these observations would improve the service failed.

[Hypothesis](../GARDENIA.md) · [Observations](../GARDENIA-READ.md) · [Equation](../GARDENIA-FLOW.md) · [Fitting](../GARDENIA-FIT.md) · [Signed control](../GARDENIA-SIGNED.md) · [Decision](../GARDENIA-DECISION.md)

## Why try it?

Suppose a reader assigns higher probability to finding a complete answer in a sentence than in the same sentence with an adjoining one. The second display contains the first. Such forecasts cannot both be correct probabilities for the same containment event. There are also consistency conditions on overlapping intervals even when their scores increase with length.

We measured one, two or three consecutive cells at a time near twelve high-scoring regions. Each cell ends at a sentence or passage boundary, or at a split needed to stay within 32 words. The frozen relevance reader saw the question and that actual excerpt. No hidden marked evidence or answer was provided. The training books supplied 175,003 observations. We fitted predictors of complete containment and the smallest containing interval. The test books supplied 448,940 further readings.

The [differential equation](../THEORY.md#929-reconcile-graded-evidence-by-a-constrained-flow) moves probability among minimal intervals, preserving nonnegative masses totaling at most one. The remaining mass allows for an unobserved answer. At equilibrium the implied cumulative probabilities are as close as possible in squared distance to the initial scores. A separate version also penalizes disagreement with the direct predictor. We used the same prior location proposals, extraction, sentence protection and nested display optimizer for all matched comparisons. We also [optimized the signed scores](../THEORY.md#930-a-fair-signed-comparison-under-a-hard-word-budget) directly, so the control never had to throw potentially useful negative evidence away.

## The location problem remains

Of 1,800 questions, 1,501 have a complete literal occurrence somewhere in the supplied text. Just 1,282 have one in a measured interval. The other 518 questions stay in the denominator. Three requests had repeated occurrences in the text, but no question required more than one minimal measured interval. The projection guarantee applies to this measured target for all 1,800.

| Full-information forecast | Mean squared error on containment | Mean squared error on minimal intervals | Correct first location |
|---|---:|---:|---:|
| Unconstrained mixed differences | 0.008041 | 0.002614 | 434 |
| Negative mass clipped and rescaled | 0.007927 | 0.002484 | 434 |
| Direct location prediction | 0.008087 | 0.002415 | **487** |
| Cumulative projection | 0.007986 | 0.002482 | 429 |
| Joint projection | **0.007891** | **0.002376** | 477 |

Unconstrained differences produced 177,163 negative masses. Projection removed them and reduced per-question squared cumulative error on **1,800 of 1,800** requests. Yet choosing the most likely minimal interval lost 58 correct locations against the direct prediction, −3.22 points [−4.67, −1.78]. The joint projection won on average squared error. The development screen comparison had instead selected the cumulative projection with the earlier prior mixed in equally. We retained that selection.

## The actual nested views

All 1,800 test questions count at each width. A hit requires the entire registered phrase in one continuous displayed piece. This is exploratory on previously inspected books.

| Reader | 48 words | 112 words | 224 words | Sum |
|---|---:|---:|---:|---:|
| **Committed projection** | **712** | **1,034** | **1,218** | **2,964** |
| Same model, signed | 702 | 1,035 | 1,213 | 2,950 |
| Direct location prediction | 700 | 1,037 | 1,222 | 2,959 |
| Same procedure without new relevance values | 710 | 1,037 | 1,216 | 2,963 |
| Best new nested unprojected option per width | 713 | 1,051 | 1,228 | 2,992 |
| Strongest among 387 with verified protection | 714 | 1,062 | 1,238 | 3,014 |
| Strongest among 751 including historical alternatives | 714 | 1,062 | 1,238 | 3,014 |

The gain over the same signed forecast at 48 words was +0.56 [0.22, 0.94] percentage points, with simultaneous limits [0.14, 1.06]. Across all widths the difference was +0.26 [−0.04, 0.56]. Against the 751-way comparison the results were **−0.11** [−1.11, 0.17], **−1.56** [−2.78, −0.78] and **−1.11** [−2.22, −0.50]. The mean was −0.93 [−1.70, −0.61]. Reselect competitors in each of 10,000 paired whole-book draws. The same three leaders were obtainable from the 387 choices with checked protection.

Every earlier word remained visible and no sentence with a detected negation cue was cut. The mean lengths were 46.23, 111.04 and 223.70 words. One first view was empty. Removing protection gave 733, 1,037 and 1,218 hits, with 680, 773 and 893 cut marker-bearing sentences. This diagnostic is ineligible. A complete protected phrase is not proof of answer correctness.

## Why stop refining this version?

The solver certified optimality on the selected forecast for 1,790 of 1,800 questions. The largest unresolved objective gap on the other ten was 0.000571 on a scale of one. The forecast needed the additional readings of **13,733,297 words** and 27,862,300 input tokens. Those readings took 2,692.79 s under concurrent load. A matched analysis omitted their scores and lost just one complete phrase across 5,400 displays. This is an expensive way to obtain little net information for the final decision.

On 648 small problems, the largest disagreement with support enumeration was below $5\times10^{-16}$. A preliminary run with 119,997 unknowns exposed a loss of precision in locating the simplex threshold. Centering, summing and correcting the residual fixed the feasibility check. With 40,000 cells, the corrected zero-penalty solve took about 1.19 s, with a global gap of $9.27\times10^{-11}$ or less. This is a sparse synthetic inverse problem. Its scale has no direct interpretation as text quality. Separate tests covered 69,971 signed budget problems and 1,408 nested paths.

The [next test](../TULIP.md) measures what happens when new words enter the same passage. It uses shared prefixes to avoid rerunning the whole model from the start for every interval.

[Projection tests](../results/gardenia_face.csv) · [Scale](../results/gardenia_scale.csv) · [Signed tests](../results/gardenia_signed.csv) · [Actual costs](../results/gardenia_test_capture.csv) · [Selection](../results/gardenia_choice.csv) · [Forecast errors](../results/gardenia_errors.csv) · [Coverage](../results/gardenia_scores.csv) · [Paired uncertainty](../results/gardenia_paired.csv) · [Certificates](../results/gardenia_certificates.csv)
