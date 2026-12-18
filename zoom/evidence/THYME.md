# How much does answer length explain?

[Exploratory plan](../THYME.md) · [Earlier selection](POPPY.md) · [Counting argument](../THEORY.md#950-which-improvement-remains-if-all-three-answer-lengths-are-held-fixed) · [Scores](../results/thyme_summary.csv) · [Paired intervals](../results/thyme_paired.csv) · [Forced agreements](../results/thyme_forced.csv)

**Simply preferring a long reply got close to the answer specialist.** The best of 120 policies using length alone averaged 19.79 F1. The nested answer specialist scored 19.94. Its advantage of +0.15 points [−0.15, +0.43] leaves no clear separation. Repetition and distinct-word controls brought the comparison to 19.88. These alternatives need the paid responses. They do not constitute a cheaper service.

## Two different questions about the same replies

The earlier choice generated 24,371 normalized answer words across 5,400 views. The joint choice had 35,944 and the answer specialist 38,655. We first ask what happens when we **keep the exact three selected lengths for every question**. Among all legal paths of those lengths, average over every assignment of the same weight. We can do this by counting completions of the two links on either side of the middle choice. The labels are used only after assigning probabilities. No question is removed, including those for which the answer is forced.

| Choice | Mean F1 | Matched legal alternatives | Difference in points, paired 95% limits |
|---|---:|---:|---:|
| Earlier fixed selection | 15.09 | 15.09 | −0.003 [−0.065, +0.056] |
| Joint field | 18.82 | 18.71 | +0.104 [+0.038, +0.172] |
| Joint direct | 18.93 | 18.79 | +0.143 [+0.070, +0.219] |
| Answer field | 19.94 | 19.75 | +0.187 [+0.094, +0.284] |
| Answer direct | 19.59 | 19.47 | +0.126 [+0.057, +0.200] |

The joint field's matched set contains 513,805 out of 1,570,691 legal paths on the 220-policy menu. On 70 questions only one such path exists. Yet at 48, 112 and 224 words **1,341, 1,390 and 1,422** questions have the same normalized reply on every path of the selected lengths. The pointwise F1 intervals include zero at the first two widths. On supporting phrases the joint selector gained 0.49 percentage points [0.20, 0.79] on average over the matched distribution, while still trailing the original chosen displays by 60 hits. These conditional results cannot separate length from every other predictor that might have chosen it.

## What if we never see the preferred lengths?

Compare all 60 length rules twice, using either the best legal path or independent choices. Each can see only lengths of normalized tokens, decoder outputs or characters. Recompute the best in each of 10,000 paired whole-book draws on all 1,800 questions. The best single rule by mean F1 chose the most normalized tokens at each width with no reward beyond 24. It could drop earlier words. A length-only rule with nesting reached 19.30. The answer specialist beat that restricted set on average by 0.63 [0.31, 0.93], but its 224-word interval still included zero. Adding eight controls for repetition and diversity yielded a best nested comparison of 19.39 and widened the evidence against attributing the result specifically to the field.

Our primary measurement is word overlap against an answer, which rewards some longer replies. The number of exact answers, the independent source checks and the response to human-written changes of meaning prevent a larger overlap number alone from settling the question. A fair next comparison gives a cheap rule the same responses and charges the reader for producing each one.
