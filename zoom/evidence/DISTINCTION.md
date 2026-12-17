# Can we preserve the account without losing the clues?

**The writer improved ordered word overlap by 0.32 points but missed the identification goal.** On 15 books the shortest view gained 4.85 points of identification over the earlier specialist. The largest lost 5.58. The average change across three levels was −0.43 points [−3.49, 3.17]. The validation result had been +6.79. A separate control that gave credit only for matching the correct chapter scored higher on both measures.

[Question](../DISTINCTION.md) · [Frozen choices](../DISTINCTION-MENU.md) · [Selected pair](../output/distinction-choice.json) · [Rebuild](../REPRODUCE.md)

## Why a sentence can lose its value

Suppose two passages both tell us about the same wedding. The first might match a human description well. The second can score highly when assessed alone, yet add few new words to the match once the first is visible. There is also a second cost. With several weddings in one novel, this description might point a reader to the wrong chapter.

We measured both effects separately. For the first, the [training calculation](../THEORY.md#741-measuring-the-effect-of-a-whole-passage-in-context) asks what changes if one whole source unit is either present or absent in a partly visible account. It keeps all units in source order. The best ordered match to the human text can only grow with an addition. Its F1 score can fall when the gain is too small to pay for the added words.

| Training quantity | 64 words | 144 words | 256 words |
|---|---:|---:|---:|
| Average words visible in sampled contexts | 63.87 | 143.51 | 254.06 |
| Total new ordered matches relative to adding each unit alone | 58.67% | 41.44% | 30.81% |
| Units whose average effect on F1 was negative | 10.47% | 22.26% | 39.63% |

We sampled 19 masks per chapter including the empty mask. This produced **27,783,567** comparisons on 602,479 units in 3,177 chapters of 128 fitting books, with 7,623 human descriptions. For each unit the effect at a scale is averaged over all descriptions of its chapter and the six masks at that scale. The table counts units equally. A [faster calculation](SPLICE.md) reproduced every checked label. We trained separate predictors of matches in isolation, changes in matches and changes adjusted for F1. Each received the same 196 features from 173,590 sampled units. Some features came from older models trained on the same fitting books.

For the second effect, each chapter has a predicted description formed from the estimated importance of words in the book. Each description distributes a total probability of one over competing displays. A new passage can attract the right description and also steal credit from other chapters. We [integrated the rate of change of the log score](../THEORY.md#743-the-cost-of-attracting-another-chapters-reader) across the entire addition. The result is a short formula. Computing that formula directly gives the same answer as solving the probability equation exactly. The writer combines this effect with predicted ordered match credit and a hard limit on displayed words.

[Input audit](../results/distinction_training.csv) · [Counterfactuals](../results/distinction_chapters_fit.csv) · [Fitted models](../results/distinction_fit.csv) · [Passage selection](../src/distinction.py)

## How we chose the writer

On 19 validation books the F1-adjusted forecast with a competition weight of 0.5 scored 54.06 on identification and 14.18 on ROUGE-L. The strongest eligible direct alternative scored 54.02 and 13.72. The older specialist scored 47.26 and 13.84. Substituting its forecast into the new competition rule scored **57.76 and 13.62**. This last result deserves attention, but it was outside the eight candidates eligible for the main choice. We kept both predeclared selections and tested the substitution separately.

[All validation scores](../results/distinction_val_summary.csv) · [Validation differences](../results/distinction_val_contrasts.csv) · [Committed test positions](../output/distinction-test.npz)

## The 15-book test

An independent MiniLM encoder matches each human description to a chapter of the same book using only the words on display. A lexical reader uses BM25 instead. A third measure, ROUGE-L F1, scores how much of the human account occurs in the same word order. Each chapter averages its own references, then each book averages its chapters. The 15 books and three widths receive equal weight. The 467 chapters have 949 distinct descriptions.

| Words | Identification, specialist → selected | Change and 95% interval | Ordered overlap, specialist → selected | BM25, specialist → selected |
|---|---:|---:|---:|---:|
| 64 | 37.57 → 42.41 | +4.85 [−2.61, 14.58] | 11.82 → 12.12 | 42.59 → 45.94 |
| 144 | 44.91 → 44.35 | −0.56 [−9.58, 8.15] | 14.63 → 15.02 | 53.90 → 60.33 |
| 256 | 57.29 → 51.71 | −5.58 [−11.86, −0.09] | 15.63 → 15.90 | 65.90 → 72.66 |
| **Mean** | **46.59 → 46.16** | **−0.43 [−3.49, 3.17]** | **14.03 → 14.35** | **54.13 → 59.64** |

The target is a gain of at least four identification points with at most half a point lost on ordered overlap. For each of the two differences use the lower 2.5th percentile of 10,000 paired book resamples. Ordered overlap improved by 0.32 [0.08, 0.55]. Identification failed. BM25 gained 5.51 [2.09, 9.17], but the neural cosine with the correct description fell by 3.39 [2.50, 4.43] points on the same scale of 100. A lexical advantage can accompany a loss of information relevant to this independent reader.

[Complete table](../results/distinction_test_summary.csv) · [Paired differences](../results/distinction_test_contrasts.csv) · [Joint test](../results/distinction_test_goals.csv) · [Per book](../results/distinction_test_books.csv)

## Was the equation responsible?

| Reading rule, mean across levels | Identification | Ordered overlap | BM25 |
|---|---:|---:|---:|
| Earlier specialist | 46.59 | 14.03 | 54.13 |
| Direct comparator selected on validation | 47.56 | 13.70 | 69.68 |
| New forecast, fixed initial competition | 44.99 | 14.26 | 61.35 |
| New forecast, first derivative | 48.75 | 14.35 | 63.83 |
| New forecast, matching this chapter alone | **49.28** | **14.49** | 63.40 |
| New forecast, exact change in competition | 46.16 | 14.35 | 59.64 |
| Exact change, with the older specialist's forecast | 50.53 | 13.63 | 65.45 |
| Exact change, independent restart at each width | 48.06 | 14.38 | 60.84 |

Computing the exact competition change instead of its first derivative altered the next choice at 4,654 of the selected writer's 10,051 decisions. The accumulated log score and a direct recalculation agreed to within $4\times10^{-13}$ at every level of that writer. The model assigned more credit to its own predicted accounts as the displays grew. No such guarantee holds for actual readers. Exact competition lost 2.59 identification points [−5.94, 0.22] against the derivative. Using only the correct chapter's score also took 1.39 seconds against 2.70 for exact competition. We have no evidence here that the extra work is beneficial.

Restarting at each width gained **1.90 points [0.29, 3.73]** over carrying earlier words forward. It discarded 2,290 previously shown words in 287 chapters on the step to 144 words, then 2,081 in 243 chapters on the step to 256. Even though the selected writer kept every word, going from 64 to 256 improved identification on 160 chapters, tied on 261 and hurt 46. Ordered overlap fell on 96. This suggests planning early views with the final account in mind. The comparisons among alternatives are exploratory. We have repeatedly used these same books.

## What survives in memory?

For the selected writer the views averaged 63.59, 142.57 and 252.15 words. These came in 5.56, 10.83 and 16.75 separate runs on average. One chapter used **46** separate runs at the largest width. Seeing the correct chapter may still leave the reader with a fragmented account. The position masks for one writer took 33,132 bytes across the 15 test books, excluding container overhead, source text, model and unit boundaries. The source has 1,232,884 words. Even an exact score cannot restore discarded text without those sources.

The shared test preparation took 4.54 seconds. Selection across all twelve new rules took 27.50 seconds. Reopening and checking the displays took another 1.16 seconds. These costs exclude prior training and the external reader. Every earlier top-one decision was reproduced on both panels.

[Selection times](../results/distinction_test_times.csv) · [Costs](../results/distinction_test_cost.csv) · [Numerical audit](../results/distinction_test_potential.csv) · [Reopened scores](../results/distinction_test_audit.csv) · [Reversals](../results/distinction_test_changes.csv)
