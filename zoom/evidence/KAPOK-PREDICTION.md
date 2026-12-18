# Can training against all the screens find the right answer?

**The additional spatial loss did not reliably improve where to look.** A cheaper direct training objective gave the strongest short-screen answer location. One earlier reader still led on the two longer screens. The best observed final answer F1 increased slightly to 41.86. That policy used the direct categorical model with a separate verdict fallback.

[Question](../KAPOK.md) · [Derivation](../THEORY.md#1015-learning-a-distribution-from-every-possible-screen) · [Training](../KAPOK-LEARN.md) · [Decision rules](../KAPOK-DECIDE.md) · [Measurements](KAPOK-INPUTS.md) · [Physical limits](KAPOK-BANK.md)

## A single physical nomination

The model chooses one entire ordered set of answer components per question, using the exact same candidate set and 213 input measurements for all learned alternatives. A correct answer must agree with at least one full set of human source coordinates. Each width column additionally requires that all the components *can* fit legally, including the wider sentence protection. The result precedes any attempt to draw the display. Counts use all 7,830 evaluation questions. Of these, 3,340 admit a literal answer, 198 require a list, and some require a verdict or have no accepted short answer.

| Policy | Correct address | Required list | Fits 48 | Fits 112 | Fits 224 |
|---|---:|---:|---:|---:|---:|
| Full spatial loss, chosen | 1,541 | 1 | 1,329 | 1,396 | 1,483 |
| Step 16, same starting values and 96 trees | 1,542 | 1 | 1,327 | 1,395 | 1,480 |
| Page likelihood, same start and 96 trees | 1,542 | 1 | 1,331 | 1,400 | 1,486 |
| Page likelihood, constant start and 72 trees | 1,572 | 1 | 1,356 | 1,429 | 1,513 |
| Ranker, chosen | 1,571 | 0 | 1,353 | 1,421 | 1,509 |
| Earlier single-answer mode | 1,576 | 0 | 1,354 | 1,430 | 1,514 |

The chosen model used the evidence initialization and 96 trees. On 887 selection questions, it fit 99, 104 and 110 correct nominations. [All 64 fits at selection](../results/kapok_selection.csv) and [244 threshold choices](../results/kapok_thresholds.csv). The best observed 72-tree row above is an evaluation comparator.

In 10,000 paired resamples of 6,930 normalized article titles we reselected the best of 382 direct policies at each width. These include the prior 284, all 40 nonspatial training configurations and 58 other direct scores. The per-width and simultaneous 95% limits are in percentage points.

| Width | Difference | Paired interval | Simultaneous interval |
|---|---:|---:|---:|
| 48 | −0.345 | [−0.788, −0.191] | [−0.856, −0.127] |
| 112 | −0.434 | [−0.878, −0.257] | [−0.945, −0.196] |
| 224 | −0.396 | [−0.864, −0.230] | [−0.934, −0.166] |
| Mean | −0.392 | [−0.837, −0.236] | [−0.902, −0.166] |

Against the *same* initial values and number of trees the average difference was −0.038 [−0.265, 0.187] versus page likelihood and +0.026 [−0.162, 0.212] versus step 16. The mean gap to the direct set was −0.726 in the earlier overlap group and −0.027 in the other group, where only 87 of 3,653 have a literal answer. The evidence on transfer is thin. The title resampling accounts for comparator selection within this menu. It does not erase the study history on these articles. [All 406 nominations](../results/kapok_eval_pointers.csv) · [Width comparisons](../results/kapok_eval_widths.csv).

## Answers that would be sent

| Policy | Issued | Right | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Primary, posterior threshold alone | 2,647 | 1,256 | 47.45 | 36.34 | 41.16 |
| Same model with earlier verdict fallback | 2,733 | 1,287 | 47.09 | 37.24 | 41.59 |
| Matched page likelihood, threshold alone | 2,869 | 1,289 | 44.93 | 37.30 | 40.76 |
| Best direct, page likelihood with fallback | 2,411 | 1,228 | 50.93 | 35.53 | 41.86 |
| Previous best observed | 2,413 | 1,225 | 50.77 | 35.45 | 41.74 |

Recall uses the 3,456 questions with a human short answer. The primary lost 0.701 F1 points [−1.834, −0.318] versus the best of 810 direct controls. It gained 0.401 [−0.183, 0.968] over the matched page likelihood. We cannot establish either an advantage over the latter or a reproducible gain from the new highest score. All 906 answers include variants with and without a separate earlier yes/no predictor. The strongest direct policy used the constant start at 96 trees, then the posterior threshold and verdict fallback. The fallback needs that additional reader. [Answer table](../results/kapok_eval_answers.csv) · [Recomputed comparisons](../results/kapok_eval_paired.csv).

## Reproducibility and implications

[Sixteen LightGBM fits](../results/kapok_models.csv) used 580 marked candidates on 2,615 fitting questions and matched on refit. The initial run took 411.39 seconds and the repeated one took 415.00. Setup recorded on each model row is shared. [Selection](../results/kapok_val_decisions.csv) and [evaluation](../results/kapok_eval_decisions.csv) recomputed all saved outputs against their numeric inputs. The latter covered 1,308,267 distinct nominations. The 371,096,105 private bytes include logits for the whole experimental menu. These costs exclude obtaining the original observations, so they cannot be used as a service claim. The grade was repeated from source annotations and replayed from grouped totals.

The gap between potential and achieved coverage is much larger than the difference between step 16 and exact training. At 48 words the frozen bank admits 2,245 correct nominations. The best individual rule realizes only 1,356. A grader could find 2,675 given every legal answer inside the observed windows. A [layout test](../MORINGA-LAYOUT.md) can assign some room to second choices. Recovering a missing answer, predicting an entire list, and recognizing when to abstain remain distinct problems.
