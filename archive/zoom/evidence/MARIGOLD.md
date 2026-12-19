# Can we choose a better literal answer without generating candidate replies?

[Study](../MARIGOLD.md) · [Prediction](../MARIGOLD-FIT.md) · [Decision](../MARIGOLD-DECISION.md) · [Seven measurements](../THEORY.md#956-seven-conditional-measurements-for-a-length-dependent-word-score) · [Paired results](../results/marigold_paired.csv)

**Predicting the contribution of individual answer words improved mean F1 from the best earlier 25.57 to 33.56.** The paired difference was +7.99 points [7.13, 8.53]. The gain over earlier answers cleared the uncertainty test at all three widths. Fresh direct alternatives using the same new idea reached 34.05. After excluding all question words from answers and references, even the gain over earlier work was uncertain. These are exploratory tests on the same 1,800 questions in 60 books. Semantic zoom remains open.

## What changed

For each word type in the 32 retrieved neighborhoods, we estimate how likely the first, second or third copy is to occur in an answer. We also estimate how long a reference containing that copy might be. A correct word matters more in a short answer than in a long one. The [interval search](../native/marigold_focus.cpp) adds the expected credit of each copy at a proposed length and selects **one literal span of at most 48 words inside a single visible source piece**. The pointer highlights words already counted in the display. Gaps remain explicit. Neither a generated answer nor the true supporting passage is required by the chosen method.

The [24 fitting books](../results/marigold_coverage.csv) supplied 720 questions, 1,120,487 possible copy events and 13,026 positive events. The [choice on 16 development books](../results/marigold_choice.csv) put equal weights on original and question-excluded F1. To choose a screen, add 0.35 times the predicted probability of a complete quotation to that answer score. Find the best nested path through the three budgets. Freeze the choices and every evaluation address before grading. No answer grade entered the reader.

## First compare with the earlier answers, then give competitors the new ingredients

| Words | Earlier best F1 | Chosen F1 | Gain on earlier best, 95% limits | New direct best | Difference from strongest, 95% limits |
|---:|---:|---:|---:|---:|---:|
| 48 | 26.34 | 33.29 | +6.95 [5.92, 7.69] | 34.05 | −0.76 [−1.28, −0.41] |
| 112 | 25.22 | 33.70 | +8.47 [7.48, 9.00] | 34.00 | −0.30 [−0.89, +0.01] |
| 224 | 25.15 | 33.69 | +8.54 [7.51, 9.28] | 34.10 | −0.41 [−1.02, +0.02] |
| Mean | 25.57 | 33.56 | +7.99 [7.13, 8.53] | 34.05 | −0.49 [−1.02, −0.17] |

The old comparison contains 16,272 earlier highlights and 908 answer options, including the blank-context reader. We exclude question-copy tricks. The new direct comparison adds 16,236 settings. A single strongest direct rule across the widths reached 33.99. Restricting the new direct comparison to 12,708 nested settings with no candidate replies still left a mean deficit of 0.47 [0.15, 1.00]. The [complete results](../results/marigold_paired.csv) use 10,000 paired whole-book draws and select the best eligible alternative again in every draw. Even the more conservative simultaneous lower endpoints across three measures and four summaries were +5.46, +7.11 and +7.10 **for original F1 against the earlier options**. None of that establishes a win against current direct controls.

| Words | Excluding question words | Strongest prior | Strongest direct | Complete phrases on screen | Best protected comparison | Exact answers |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 25.38 | 23.12 | 27.95 | 720 | 727 | 6 |
| 112 | 25.42 | 25.05 | 27.91 | 1,071 | 1,088 | 6 |
| 224 | 25.29 | 24.43 | 27.81 | 1,252 | 1,259 | 6 |

On this [question-excluded check](SALVIA.md), the mean difference from earlier alternatives was +1.16 [−0.06, +2.15]. Against current direct controls it was −2.53 [−3.31, −2.01]. Optimizing only for this measure with the same model raised it from 25.36 to 27.87, while original F1 fell from 33.56 to 29.34. Different objectives favor different words. A method that merely repeats the question can still get **37.87 original F1**, underscoring why the additional checks matter.

## What did the equation contribute?

* **Nearby words.** For positive and negative changes of relevance, propagate influence in both directions along each retrieved piece. The [recurrence](../THEORY.md#957-a-local-transport-signal-and-its-direct-control) agreed with direct weighted sums on the tested questions. Compared to the identical placement and scoring rule using signed changes and ordinary moving averages, adding these features changed mean F1 by −0.04 [−0.35, +0.27]. No distinct quality advantage was established.
* **Reference length.** Conditional distributions improved the question-excluded score by +1.35 [0.91, 1.82] over constant lengths and by +0.73 [0.40, 1.09] over conditional arithmetic means at matched settings. Original F1 changed by +0.29 [−0.01, +0.60] and +0.04 [−0.21, +0.29]. Modeling a distribution matters for some scores.
* **Representation.** Seven reciprocal measurements suffice to represent each conditional length contribution with less than 0.006% relative error for integer lengths 1 through 64. Here the longest modeled reference was 54 and the longest normalized focus in evaluation was 48. The maximum absolute difference in a predicted optimal score was 0.00000722. The [evaluation comparison](../results/marigold_test_precision.csv) found **56 different interval choices in 2,500,710** comparisons, concentrated in three books. The [development comparison](../results/marigold_val_precision.csv) found zero in 678,840. The selected policy and its full-distribution counterpart had identical per-book totals for the three headline metrics. This does not certify identical pointers. [Other menus](../results/marigold_identity.csv) differed by up to 0.056 points. The bound assumes a given law and cannot make a mistaken forecast accurate.

## What still fails

Every earlier word remained visible. The exact initial pointer remained selected on 1,303 requests at 112 words and 1,150 at 224. Although complete quotations jumped from 720 to 1,252 on screen, they fell from 213 to 191 in the [highlight itself](../results/marigold_summary.csv). The wider cue audit flagged possible omissions in 156, 175 and 175 displays and in 157, 191 and 196 highlights. Our original cue guard was preserved throughout. Linguistic scope requires a separate evaluation.

With an answer key the best legal highlights on these same screens could score 43.25, 47.44 and 49.68 F1. The [union of available screens](../results/marigold_supply.csv) permits 47.52, 50.43 and 51.25. Among 35,814 normalized reference words, the 32 input regions lacked 5,622 occurrences. Restricting credit to three copies lost a further 105. Counting only modeled copies on the chosen replies changed mean F1 by about 0.01 points. Improving the available words and recognizing a coherent answer matter more here than extending the arithmetic precision.

## Cost and reproducibility

On the [60 evaluation books](../results/marigold_test_choices.csv), 166,714 distinct question-and-width displays shared 17,558,238 legal focus intervals. The selected policy uses zero new generated answers versus 110,861 distinct prompt evaluations in [DILL](DILL.md). It still requires retrieval and initial readers over the 32 proposals, word measurements, [269,513 prefix observations](TULIP.md), the screen menu, copy forecasts, interval search and output. The previous POPPY controls still incur their full answer bill. The multi-method CPU choice pass took about 321 seconds on previously acquired inputs under concurrent activity. This is neither a standalone service clock nor evidence of a twofold saving.

The first test grade stopped on an array-axis assertion before saving scores. A mixed integer and array index moved the policy axis in front of the book axis in an independent check against DILL. We verified the shapes, corrected the order, added a test, replayed development and regraded from the **unchanged** sealed positions. All 226 matching controls reproduced the earlier quotation counts and oracle totals. The [anonymous archive](../results/marigold_test_books.npz) also reproduces the 215 TULIP controls.
