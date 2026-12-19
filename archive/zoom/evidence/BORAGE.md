# Does supervised reading help when the supporting paragraph is unknown?

**Yes on the full development collection.** Training and refitting lifted exact short-answer F1 from 26.59 to 34.87. The strongest direct rule reached 35.37. The same display rule showed more complete answers at all three widths. Most of the gain came from questions already present in an earlier short-answer benchmark. This is an exploratory follow-up on Natural Questions, with no claim about unseen test performance.

[Training](CUMIN.md) · [Frozen full-page design](../BORAGE.md) · [Cross-reader comparison](../BORAGE-PAIR.md) · [Selection results](BORAGE-SELECTION.md) · [New interval reader](TARRAGON.md)

## Which information made it through the reader?

We started with a question and its unmarked Wikipedia page, including the public candidate list. Each reader saw the same inputs and at most 16 retrieved candidates, with no reference passage marked. After one pass of training on 49,942 separate positive examples, we refitted coefficients on 2,615 pages and chose thresholds on 887. We ran 122,222 trained neural evaluations on the 7,830 evaluation questions. We retained absent candidates, unanswerable pages and all failures. We compared sealed predictions by question across both readers.

| Opportunity across the retrieved candidates | Original | Trained |
|---|---:|---:|
| A retrieved parent contains the literal answer | 3,241 | 3,241 |
| Some neural crop contains it | 3,097 | 3,097 |
| The allowable endpoints can express it | 2,896 | 2,896 |
| The first proposal in some candidate contains it | 1,377 | 1,968 |
| One of the first six does | 2,101 | 2,536 |
| Some proposed answer set matches | 2,138 | 2,557 |
| Of those, complete multi-part answers | 83 | 65 |

The table measures availability before selection. A better first span accounts for much of the change. The number of complete multi-part proposals **fell by 18** among 198 multi-part questions. Simply widening a single span cannot fix a missing distant part.

[Original supply](../results/chervil_eval_qa_supply.csv) · [Trained supply](../results/borage_eval_qa_supply.csv) · [Reader receipt](../results/cumin_read_validation.csv)

## Which answers reached the reader?

Keep `field_half` for the answer and `average_half_mixed_keep` for the display. Counts at 48, 112 and 224 measure a complete annotated text answer at its source positions anywhere in the view. They are distinct from correct answer pointers. F1 uses exact answer criteria with refusal. Of 7,830 questions, 4,608 had an accepted long answer, 3,456 had a short answer, 3,340 had a literal text option and 122 had a verdict option. A question can admit multiple kinds.

| Outcome | Original | Trained | Paired change in points, 95% interval | Strongest direct |
|---|---:|---:|---:|---:|
| Long answer F1 | 47.92 | 51.36 | +3.44 [2.30, 4.60] | 52.41 |
| Short answer F1 | 26.59 | 34.87 | +8.28 [6.71, 9.89] | 35.37 |
| 48 words | 1,923 | 2,233 | +3.96 [3.40, 4.52] | 2,355 |
| 112 words | 2,173 | 2,406 | +2.98 [2.49, 3.48] | 2,573 |
| 224 words | 2,431 | 2,582 | +1.93 [1.51, 2.36] | 2,774 |

The adapted rule issued 2,210 short answers. It got 988 right, made 607 wrong choices on questions with an answer and issued 615 false answers on the remaining pages. It missed 1,861 by declining to answer. Forcing an answer on every page reduced F1 to 25.20. Even a threshold chosen with the evaluation key would score 35.83 on this rule. The paired short-answer difference versus the strongest direct rival was −0.50 [−1.26, +0.06]. The long-answer difference was −1.05 [−1.82, −0.37].

For display, the mean change against the earlier reader was +2.95 [2.54, 3.38] points. Direct choices subject to the same nesting and wide cue rules showed 2,230, 2,401 and 2,594. The mean gap was −0.02 [−0.23, +0.04]. The broader direct menu in the table allows independent winners at each width. Selecting a display on the 887 pages instead gave `field_strong_mixed_keep` with 2,223, 2,384 and 2,571. We used 10,000 paired resamples of 6,930 normalized titles, with strongest controls reselected on each draw.

[Answer decisions](../results/borage_eval_qa_summary.csv) · [All screens](../results/borage_eval_screens.csv) · [Matched comparisons and simultaneous intervals](../results/borage_eval_comparison.csv) · [Anonymous title counts](../results/borage_eval_joint.npz)

## What changes off the familiar questions?

Of the 4,177 questions overlapping the earlier short-answer collection, 3,253 had literal answers. Among 3,653 other questions, just 87 had literal answers and 116 had verdict options. These strata differ sharply in answerability and task.

| Questions | Original short F1 | Trained short F1 | Paired change | Best direct |
|---|---:|---:|---:|---:|
| Overlap | 28.64 | 38.32 | +9.68 [7.97, 11.36] | 39.76 |
| Others | 11.38 | 9.68 | −1.70 [−5.11, +1.79] | 16.59 |

The independent [English transfer check](TARRAGON-ENGLISH.md) places another limit on generalization. The experiment establishes the effect of replacing and recalibrating the reader as a package. A specific benefit of solving an equation requires a separate matched comparison. Serving cost requires a live test.
