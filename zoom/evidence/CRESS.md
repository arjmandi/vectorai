# Can we choose a better reply with five or six observations?

[Motivation](../CRESS.md) · [Prediction check](CRESS-CHECK.md) · [Acquisition](../CRESS-ORDER.md) · [Final purchases](../CRESS-FINISH.md) · [Evaluation](../CRESS-GRADE.md) · [Price proof](../THEORY.md#953-when-does-adaptive-reading-beat-every-fixed-budget-mixture)

**The adaptive rule averaged 5.49 reads on 1,800 questions. A simpler prior ranking paid less and matched or exceeded it on every primary number.** The proposed policy needed 9,890 calls. Four exploratory prompts ordered by their initial scores and then enough prompts to finish a legal path needed 9,807. At the same mean work as the proposal, a query-independent mixture of fixed-depth policies also achieved higher answer F1 and better phrase coverage. The proposed reading policy fails the current test.

## What did a purchase reveal?

For each question start with the actual candidate excerpts of 220 earlier policies. The new selector knows which shorter displays are retained by a longer one. It can estimate answer F1 and the chance of containing a whole supporting phrase without generating answers, using the question, source geometry and 14 localization forecasts. It then asks which prompt could change the best joint choice at 48, 112 and 224 words. An observation changes scores and uncertainties throughout a model of related alternatives. Its estimated value is the expected increase in the best sum of three scores. One response can serve multiple identical prompts **only inside that request**.

We used the [one-observation calculation](../THEORY.md#952-exact-one-step-value-from-the-corners-of-the-best-path) with a Gaussian approximation, treating overlap in wording, position and interval coverage as predictors of shared changes. This assumption reduced error on unobserved forecasts in [development checks](CRESS-CHECK.md). A direct solve using each prefix's observations reproduced all 1,040 audited acquisition sequences and path choices on 16 development questions. The two formulas implement the same policy. Neither has a statistical advantage over the other.

The [development selection](../results/cress_choice.csv) had at most eight calls per question on average. Among 21 qualifying nested proposals, select the least unfavorable of six gaps against the best development choices over 2,320 controls. The winning rule gave the two objectives equal weight and stopped when the largest modeled increase fell to 0.002 per width, or after 32 explorations. That stopping cost excludes the **mandatory** purchase of each missing final prompt. We include all such purchases in every count below. The final path maximizes its measured score among fully observed paths. No answer grade, unpaid after-reading forecast or unknown output length entered the acquisition order. [All 60 books](../results/cress_test_commit.csv) had committed answers before the new grading step.

## What did the reader return?

| Evidence words | Adaptive F1 | Initial ranking, then finish | Strongest direct at equal or lower cost | Adaptive hits | Initial ranking hits | Strongest direct hits |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 15.62 | 15.71 | 16.81 | 708 | 708 | 719 |
| 112 | 16.69 | 16.81 | 17.41 | 1,041 | 1,049 | 1,062 |
| 224 | 15.68 | 16.07 | 16.86 | 1,216 | 1,218 | 1,236 |

The simpler ranking is a single nested method using four exploratory readings, selected here as a witness to the price failure. The direct maxima can differ by outcome and width. They include independent decisions and every eligible member of this menu, even if it did not win on development. We also include the original 220 policies. The first column for each outcome is the one preselected proposal. It returned four exact answers per width. The order and price of an alternative can depend on the specific question, but a comparison never selects the winner for each question using grades.

There were no lost source words or broken protected units, but 628 questions had at least one F1 decline, including 103 declines at an expansion which first completed the quotation. Detected answer polarity changed on 159 questions. As [human scope changes](BLUEBELL.md) show, preservation of earlier text cannot establish preservation of meaning.

## Does adaptive allocation help?

The [paired comparisons](../results/cress_paired.csv) use 10,000 whole-book resamples. All questions and views for each sampled book stay together. The table uses the **best mean of a single policy** or of an allowed mixture over policies. The file also provides the stronger benchmark allowed to reselect separately at each width, hard groups and simultaneous checks. Positive differences favor the adaptive method. Intervals are pointwise 95% limits in points. The evaluation is exploratory on familiar books.

| Comparator | Mean F1 | F1 gap | Complete support | Support gap |
|---|---:|---:|---:|---:|
| Proposed | 16.00 | — | 54.91% | — |
| Earlier MAGNOLIA | 15.09 | +0.91 [0.67, 1.15] | 55.13% | −0.22 [−0.91, +0.44] |
| Four by initial ranking | 16.20 | −0.20 [−0.42, +0.02] | 55.09% | −0.19 [−0.46, +0.07] |
| Shuffled exploration depths | 16.12 | −0.12 [−0.31, +0.07] | 55.00% | −0.09 [−0.43, +0.22] |
| Best length and diversity decisions on the identical purchases | 16.14 | −0.14 [−0.25, −0.05] | 54.98% | −0.07 [−0.31, +0.07] |
| Best direct nested within the call price | 16.70 | −0.71 [−1.07, −0.43] | 55.35% | −0.44 [−1.13, −0.24] |
| Fixed depth within the call price | 16.91 | −0.91 [−1.28, −0.64] | 55.35% | −0.44 [−1.15, −0.19] |
| Best mixture at matched mean work | **17.08** | **−1.08 [−1.45, −0.85]** | **55.35%** | **−0.44 [−1.15, −0.24]** |

On the 854 questions with at least 60 inputs, the F1 deficit to the equal-work mixture was 1.18 points [0.88, 1.76]. On the 328 questions where no single display had one third of the proposal mass at any width, it was 1.79 [1.23, 2.76]. Both also lost on support. The answer specialist used 13,055 calls and scored 17.18 F1. It beat its shuffled version by 0.24 [0.02, 0.45] but lost 0.43 [0.29, 0.77] to mixtures and lost 1.31 points of support. The support specialist used 5,459 calls and scored 55.07% support with no established gain. A shuffled control alone would be misleading.

## What would the service pay?

Of the 9,890 [charged calls](../results/cress_cost.csv), 6,038 were explorations and 3,852 completed the returned paths before reranking. We counted 2,358,253 unpadded input tokens and 80,362 generated tokens. Applying the identical threshold to independent estimates took 30,364 calls, but reached 17.50 F1. At all 110,861 candidate readings, the selected full-purchase reference achieved 18.61 F1. Despite the large difference in calls, the proposal fell 2.73 points short of that reference on its worst component. It missed **both** the strict and one-point floors in all 10,000 draws.

At the proposal's own six observed quality scores, the cheapest qualifying fixed or direct policy required 9,807 reads under strict matching and 5,360 with a one-point allowance. Ratios relative to the proposal were 0.992× and 0.542×. The [full qualification table](../results/cress_floors.csv) separates comparable workloads, proposals that missed the floor and resamples with no comparator. A quotient reported on a failed floor is arithmetic only.

This was a replay with explicit per-method purchases, not a timed service. The [order sweep](../results/cress_test_orders.csv) simulated 65 trajectories per request and 3,671,655 exploratory purchases in 490.07 seconds of controller work under load. Retrieval, measuring 14 forecasts, real answer generation, verification and formatting would all require additional work. In particular it cannot replace the [10,000-request cost test](QUEUE-LIVE.md). [All 10,614 decisions and 220 inherited controls](../results/cress_summary.csv) retain the original answers. The [question-copy audit](SALVIA.md) asks how much of their word overlap went beyond the question.
