# Does the additional teaching signal locate more quotations?

[Selection rule](../MIMOSA-CHOICE.md) · [Training](MIMOSA-FIT.md) · [Selections](../results/mimosa_choice.csv) · [All 54 results](../results/mimosa_val_probability.csv) · [Why the decisions differ](../THEORY.md#1028-which-probability-changes-can-affect-a-quotation)

**Development result.** The primary model found 107 exact quotations in 480 questions when it could decline a request. The same formula taught on literal spans found 81. Requiring a nonempty prediction erased the difference in counts. Both had 107 exact first choices. The two sets of successes could still differ.

## Where did the other questions go?

Among 16 development books, 90 questions lacked a matching literal mark and another 24 had no valid mark within the first five retrieved passages. No additional question was lost to the 224-word cap. Of the 366 with a reachable target, one had multiple occurrences. Empty targets enter the probability loss but cannot count as a displayed quotation. Keep **480** in the performance denominator.

We ran the frozen [word reader](../results/mimosa_val.csv) over 964,913 word positions in 4,557 windows. The [prediction receipts](../results/mimosa_val_forecast.csv) cover 157,294,446 candidate intervals per setting, up to 1,573,936 on a question. Empty and nonempty probabilities summed to one within $1.34\times10^{-11}$ across the experiment. A second process reproduced all 864 receipts before grading. The [book-level grades](../results/mimosa_val_grades.csv) and choices also reproduced.

## How did the trained readers behave?

The first number column is mean negative log likelihood in natural units, smaller is better. The next two counts include the option to abstain. The last three always rank nonempty candidates. Passage counts use the sum of probability over all intervals within the passage. The hit lists require an exact start, end and source.

| Reader at selected pass | Loss | Declined | Exact | Exact if forced | Passage if forced | Exact among 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| Literal, endpoints | 3.134 | 184 | 89 | 102 | 321 | 363 |
| Literal, scaled | **3.038** | 256 | 72 | 99 | 321 | 364 |
| Literal, transport | 3.053 | 237 | 81 | 107 | 320 | 362 |
| Extended, endpoints | 3.549 | 41 | 104 | 106 | 326 | 364 |
| Extended, halves | 3.617 | 39 | 112 | 113 | 327 | 363 |
| Extended, scaled | 3.537 | 37 | 107 | 109 | 324 | 364 |
| **Extended, transport** | **3.492** | **38** | **107** | **107** | **326** | **362** |

All 16 models selected the twelfth pass by their own development loss. Both independent endpoint models retained the length adjustment. Across **all** passes and variants the halves reader at pass seven got 116 exact answers, 118 when forced. It was not selected by the registered rule.

For transport, extending supervision lowered the mean predicted probability of no target from 23.81% to 3.31%. The observed frequency under the original label rule was 23.75%. Of 237 declines with literal supervision, 82 had an empty target. Of 38 declines with extended supervision, 22 did. The changes produced a worse loss on the original labels. The extended reader recovered 272 exact targets among its first 16 guesses versus 271, and 344 among its first 128 versus 349. Its first 1,024 guesses retained 95.27% of the total predicted mass versus 74.25%, including the empty event in the denominator.

## Implication for zoom

Abstention, localization and selection of readable text are separate decisions. With fixed proportions among candidate spans, multiplying all nonempty probabilities by one positive factor cannot change the best exact-coverage display in exact arithmetic. The [proof](../THEORY.md#1028-which-probability-changes-can-affect-a-quotation) specifies the conditions. The [next test](../MIMOSA-VIEWS.md) compares what happens when plausible word pairs donate their probability to the same sentence before truncation, including against simpler models. These development counts cannot establish a semantic zoom gain.
