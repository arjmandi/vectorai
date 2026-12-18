# Can an equation for whole answers actually identify them?

**The enlarged representation solved the counting problem and failed the main reading test.** On 7,830 Natural Questions pages the primary score was 36.05 short-answer F1 against 41.74 for the strongest direct alternative, −5.69 [−7.15, −4.63]. Before any abstention it chose several components on just 22 requests. None of the 198 answers requiring several components was exactly right, even though [144 were representable](MULBERRY.md). Giving the optimizer more time changed only two delivered answers.

[Design and related work](../LUPINE.md) · [Frozen fit](../LUPINE-FIT.md) · [Decisions](../LUPINE-ANSWER.md) · [Numerical sensitivity](../LUPINE-CHECK.md) · [Reproduction](../REPRODUCE.md#oe-fit-an-equation-for-complete-answers)

## How did the information become an equation?

1. Take a question and the unmarked page. Keep all earlier input crops and observe each of the [four earlier readers](ALMOND.md). For each source word, record start and end evidence relative to the reader's null scores. Pool repeated views at the same **physical** coordinate. Equal strings elsewhere remain different candidates.
2. Build the [forward equation](../THEORY.md#1000-an-exact-field-of-answer-sets-in-overlapping-source-windows). Its six nonempty coefficients sum the weights of complete answers with one through six components. Each component is an exact word interval of up to 30 subwords. A common original crop must witness the entire set. Add one outside state representing no available supported quotation.
3. Solve the [reverse equation](../THEORY.md#1001-physical-endpoint-probabilities-from-a-reverse-field). At each word it measures how much probability depends on that word starting or ending an answer component. The revised fit uses this first pass as additional evidence. The direct fit uses the same complete support and original observations. The single-span fit gets the additional evidence but allows one part only.
4. Predict the most probable nonempty set and its mass. Restore every word interval, compare it to its original token addresses, and keep it only if its confidence clears a threshold chosen on 887 separate selection pages. A second diagnostic chooses the number of components first. A verdict check gives priority to the earlier address reader's accepted yes or no.

This numerical field is an exact implementation of a structured probability law. The learned readers and coefficients supply the observations. No image generator was used. Rewriting the calculation as a dynamic program gives the same answer.

## What was learned?

The 2,615 fitting pages contained 865 literal answers. Of those, 768 could be expressed exactly. Only **63** of 82 required multi-part answers were representable. We kept the rest as requests without a supported quotation. The three fits used 3,471,564 physical positive-length words from 40,856 input crops. All other readers' earlier results were known, so this is exploratory. The new selections and results were written separately before grading.

| Rule with threshold chosen on selection | Issued | Right | Correct lists | Short F1 |
|---|---:|---:|---:|---:|
| Independent endpoint probabilities | 1,497 | 915 | 0 | 36.95 |
| Original fixed set law | 1,983 | 1,032 | 1 | 37.95 |
| Direct fitted sets | 1,137 | 801 | 1 | 34.88 |
| **Revised fitted sets** | **1,248** | **848** | **0** | **36.05** |
| Revised plus earlier verdicts | 1,334 | 879 | 0 | 36.70 |
| Revised using unnormalized score | 2,047 | 1,109 | 0 | 40.31 |
| Fitted single span | 3,040 | 1,315 | 0 | 40.49 |
| Earlier direct leader | 2,413 | 1,225 | 3 | 41.74 |

The original answer denominator includes all 3,456 reference-positive pages, including verdicts. F1 equals twice the correct count divided by issued plus reference-positive counts, in points. The all-set fit has to spread probability over many configurations. Using a different confidence improved the same answer choices by 4.25 F1. This is a diagnostic. The predeclared posterior rule remains primary. Of its 848 correct answers, 847 were on the 4,177 pages overlapping the earlier short-answer panel. The remaining 3,653 pages had 145 issued and one correct.

[Thresholds](../results/lupine_thresholds.csv) · [All 354 answer choices](../results/lupine_eval_answers.csv) · [Selection](../results/lupine_val_answers.csv) · [Both overlap groups](../results/lupine_eval_paired.csv)

## Would showing the chosen words be enough?

These counts require the top candidate itself to match a complete literal alternative at its physical source. The columns at each width ask whether that exact answer could be shown alone, after applying the wide guard, before abstention. They are upper bounds for those fixed guesses. They do not measure incidental visibility of a different answer on a completed screen.

| Top quotation before abstention | Correct | Fits 48 | Fits 112 | Fits 224 |
|---|---:|---:|---:|---:|
| Previous direct leader | 1,570 | 1,350 | 1,426 | 1,512 |
| Revised fit | 1,539 | 1,327 | 1,399 | 1,481 |
| Single-span fit | 1,576 | 1,354 | 1,430 | 1,514 |
| Complete-set representation with the key | 3,058 | 2,675 | 2,802 | 2,935 |

The single-span comparator had six more correct first guesses than the prior leader. That small observed increase does not establish a reliable gain. The revised model trailed the expanded direct comparison by 0.34, 0.40 and 0.42 points, with simultaneous upper bounds of −0.10, −0.13 and −0.15. Choosing count first raised the revised reader's list proposals to 66 but still recovered zero complete mandatory lists. How much could perfect knowledge of count do? [Controlled test](../CHICORY.md).

We verified every title's short-answer counts for all 246 earlier decisions on six readers. For each of 10,000 paired normalized-title draws the strongest answer control was selected again among 210 previous direct rules and 84 new non-revised choices, including recomputation of the numerical controls. The latter include identical decisions. A separate comparison includes all previous decisions. The quantitative result is specific to these requests and comparisons.

[All candidate counts](../results/lupine_eval_reads.csv) · [Complete raw addresses](../results/lupine_eval_named.csv) · [Width intervals](../results/lupine_eval_widths.csv) · [Anonymous title arrays](../results/lupine_eval_titles.npz)

## Could this failure be numerical?

The test suite checked exhaustive discrete answers, derivatives, touching intervals, cropping seams, zero-cost words, repeated windows, extreme logits and ties. Across 96 fitting pages, 30 numerical checks of directional derivatives differed by less than $2.74\times10^{-9}$. The initial uncompressed equation and the collapsed version agreed on every normalizer there. The maximum difference between expected component count and summed endpoint probabilities on evaluation was below $2\times10^{-14}$.

All three fits stopped at the 100-iteration limit. We retained that result and independently repeated the training, reproducing all weights. Continuing each objective for 51 to 67 more iterations reduced the largest [computed upper bound](../THEORY.md#1002-a-stopping-certificate-for-the-complete-answer-fit) on remaining **total** objective error below $3.43\times10^{-9}$. This bound assumes exact arithmetic. Continuing the revised fit changed 11 of 7,830 proposed answers, none of their cardinalities, and two delivered decisions. Keeping the original threshold changed F1 by −0.043 [−0.127, 0.000]. Recalibrating changed it by −0.070 [−0.177, 0.000]. Reaching a good numerical optimum did not repair the missing list structure.

[Initial checks](../results/lupine_pilot.csv) · [Training receipts](../results/lupine_inputs.csv) · [Fit objectives](../results/lupine_models.csv) · [Continuation](../results/lupine_stationarity.csv) · [Answer changes](../results/lupine_eval_sensitivity.csv) · [Delivered decisions](../results/lupine_eval_stopping.csv)
