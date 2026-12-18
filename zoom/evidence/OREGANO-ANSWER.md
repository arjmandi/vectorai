# Does learning to predict a whole list help answer a question?

[Two fits](OREGANO-FIT.md) · [Reading](../OREGANO-READ.md) · [Decision rules](../OREGANO-ANSWER.md) · [Thresholds](../results/oregano_thresholds.csv) · [Paired study](../results/oregano_eval_paired.csv)

**Adding the list objective raised short-answer F1 from 34.24 to 37.07 under the same decoding rule. The strongest direct answer policy reached 41.74.** Only two of 198 required lists were exactly right before filtering, and just one reached a user. This new comparison is exploratory on the previously used 7,830 Natural Questions pages.

## What reached the reader?

Both readers took a question and an unmarked article with the original released candidate boundaries. Compare the same 54,547 [direct](../results/oregano_direct_read_train.csv) and [structured](../results/oregano_structured_read_train.csv) windows on the training-side panel, then 122,222 [direct](../results/oregano_direct_read_validation.csv) and [structured](../results/oregano_structured_read_validation.csv) windows on evaluation. Neither arm received a correct location. The reader scores the first and last words of the whole answer, internal starts and ends, and the number of components. The solver sums the weights of all legal lists of up to six parts in each observed window. The training intervention adds the log loss for the complete list. Both networks get the same solver at inference.

All 5,098 repeated windows per network agreed exactly at fixed execution shape. Every [selection](../results/oregano_val_choices.csv) and [evaluation decision](../results/oregano_eval_choices.csv) was reproduced independently. Across the four combinations the largest error in the probability and derivative identities was below $2.4\times10^{-15}$. This verifies internal arithmetic. It gives no guarantee that a high score corresponds to a real answer.

## Does better training explain the improvement?

Pick the highest scoring nonempty answer over all windows. A threshold on its probability **inside its winning window** determines whether to return the answer. Each model gets its own threshold chosen on 887 separate selection pages. Short-answer F1 counts a prediction as correct only when it matches an accepted alternative. Its formula is twice the correct count divided by the sum of the issued and positive counts, with 3,456 positives on the evaluation panel.

| [All pages](../results/oregano_eval_answers.csv) | Issued | Correct | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Direct, same decision | 1,562 | 859 | 54.99% | 24.86% | 34.24 |
| Whole-answer training, primary | 2,517 | 1,107 | 43.98% | 32.03% | 37.07 |

The matched gain was **+2.83 points [1.78, 3.91]** with 10,000 paired normalized-title draws. The primary issued 955 additional answers and got 248 more right in total. Before filtering, correct literal proposals increased by 17, from 1,431 to 1,448, a difference of +0.22 points [−0.09, +0.53]. The larger F1 change includes calibration and a large change in the fraction of questions answered. The [local probabilities](../results/oregano_eval_calibration.csv) averaged 22.85% across pages for the structured decision, compared with 18.49% exact recovery.

Allow the direct arm all 32 frozen ways to rank, filter or fall back on a verdict. Its best scored 39.46, beating the primary by 2.40 points [1.24, 3.53]. The strongest of 350 combined direct comparisons scored 41.74, leaving the primary **4.68 points behind [3.76, 5.92]**. The highest of the new structured settings used a rank prior, raw scores and a verdict fallback and reached 40.45 on retrospective inspection. We kept the original primary. The comparisons reselect the maxima on every draw.

On the 4,177 questions overlapping the earlier short-answer panel the primary gained +4.27 [3.17, 5.40] over the matched direct choice. On the other 3,653 it returned 432 answers with **four** correct. Its gain was +0.24 [−0.90, 1.42]. Those pages contain only 87 literal positives, alongside a larger share of verdicts. The primary cannot emit yes or no.

## Where did the lists go?

The direct primary never chose more than one component. The structured primary did so on one of 887 selection requests and seven of 7,830 evaluation requests. It exactly recovered one of 30 required lists on selection and two of 198 on evaluation. The strongest earlier rule recovered eight. Even if every new list had been correct, seven would have been insufficient. The [next test](../JUTE.md) separates reluctance to return a list from wrong choices at the same number of components.

| [Correct proposed text](../results/oregano_eval_named.csv) that can fit | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Matched direct | 1,242 | 1,301 | 1,380 |
| Primary | 1,257 | 1,323 | 1,399 |
| Strongest combined comparison | 1,354 | 1,430 | 1,514 |
| Primary gain in points over that comparison | −1.24 | −1.37 | −1.47 |
| [Paired 95% limits](../results/oregano_eval_widths.csv) | [−1.71, −0.91] | [−1.83, −1.02] | [−1.94, −1.14] |

The primary lost an average 1.36 points [0.91, 1.82] across widths. The simultaneous limits were negative at all three. Every count uses the same 7,830-page denominator. Here a correct pointer has to fit the budget with up to three runs under the wider cue rule. [Actually placing nested excerpts](../OREGANO-ZOOM.md), including support a reader might notice without the pointer, is a separate test.
