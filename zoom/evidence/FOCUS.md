# What if the context shrinks inside the model?

**The best conservative speedup came mostly from deciding what to inspect before verification.** The 112-token method took 40.02 seconds for 10,000 questions, including construction, compared with 282.86 for eight complete checks. A simpler rule took 42.08. The easy-to-report 7.07× ratio against eight becomes 1.05× against that rule. The score on difficult questions still fell sharply.

[Problem](../FLOW-CUTS.md) · [Cuts](../FOCUS-CHOICE.md) · [Internal forecasts](../INSIDE-SCHEDULE.md) · [Live comparison](../FOCUS-LIVE.md)

## A crop can remove information even when it preserves the answer

An initial prediction gives a distribution over the locations of possible answers. Keep all question tokens and source coordinates. Early layers can see a wide context. Later layers read a contained interval. At the transition, queries for the surviving rows can still attend to **all keys and values of the prior stage**. This computes the same retained transition as a full layer followed by indexing. The maximum measured discrepancy in that [implementation audit](../results/focus_audit.csv) was $1.91\times10^{-6}$. The [identity](../THEORY.md#160-exact-transition-on-the-rows-that-survive-a-cut) does not apply after later layers lose access to the omitted context.

We varied the layer and target width, considered a second cut and let the width depend on predicted probability mass. The table shows the 3,072 [selection questions](../results/focus_check.csv) with the same original 128-token purchase plan. The work proxy counts projections and attention products in the larger verifier. Location survival and changes are measured on paid pairs. Quality counts every question.

| Reading | Relative verifier work | Previous span still expressible | Still expressible but changed | F1 |
|---|---:|---:|---:|---:|
| No crop | 100% | 100% | 0% | 82.16 |
| Immediately keep 64 | 66.74% | 94.02% | 9.38% | 79.76 |
| After layer two keep 24 | 50.05% | 78.83% | 9.41% | 73.74 |
| Selected price rule | 97.18% | 99.47% | 2.08% | 82.06 |

The [selection threshold](../results/focus_selection.csv) allowed 0.35 points of F1 loss and 0.25 points of source loss. No direct immediate crop passed. A reader can lose necessary context around an intact quote. Paying for the layers before the crop limits the possible speedup.

## Full service including alternatives

The live study ran **111 configurations**, each on 10,000 distinct questions in the same order, charging its required index, raw question processing, search, both reading stages and answer formatting. Methods ran in randomized order within 79 blocks. The data are the known SQuAD development collection, used here to search across 2,067 paragraphs. “Difficult” identifies the 140 cases where the right source is below the first three inexpensive estimates but among the eight. No method is given that flag.

| Rule | Seconds | F1 | Source hit | Difficult F1 |
|---|---:|---:|---:|---:|
| Eight full checks | 282.86 | 83.41 | 88.27 | 42.69 |
| Earlier direct exit | 66.94 | 83.96 | 89.88 | 26.13 |
| Earlier 160-token buyer | 53.58 | **84.23** | **89.92** | 24.00 |
| Earlier 112-token buyer | 43.59 | 83.22 | 89.62 | 18.33 |
| Simple gap, 112 | 42.08 | 83.09 | 89.38 | 17.29 |
| One-stage strict, 112 | **40.02** | 83.17 | 89.42 | 16.90 |
| Two stages, 112 | 40.82 | 83.00 | 89.07 | 14.83 |
| Two stages with cut, 96 | 37.15 | 82.52 | 89.09 | 15.86 |

The [screen for leaders](../results/focus_live_test_leaders.csv) shows both point criteria and a stricter screen comparing individual lower endpoints with the allowed loss. At a one-point loss, 37.15 seconds passed on point estimates. Among those passing the stricter screen, 40.02 seconds was fastest. For **no estimated loss using lower endpoints**, the 160-token rule won. These are comparisons after looking at the results. The following intervals are per comparison, with no simultaneous protection for selecting a winner.

The 40.02-second choice accelerated the eight-read pipeline by 7.07× [6.99, 7.14], with an answer change of −0.25 points [−0.77, +0.36] and a source change of +1.15 [+0.63, +1.73]. Its ratio against the earlier 112-token buyer was **1.09× [1.08, 1.10]**. Extra decisions have a price of their own, and the denominator is important.

[All services](../results/focus_live_test.csv) · [Paired results](../results/focus_live_test_diff.csv) · [Purchasing fewer locations](SCAN.md) · [Cancelling a check](CHAMPION.md) · [Protecting difficult cases](REOPENING.md)
