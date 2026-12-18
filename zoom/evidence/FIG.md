# Can we fix the words without changing the address?

**The first queue rules this out for the available answers.** The hardest 26 requests scored 57.09 F1. Even choosing the best of 30 compact answers and the purchased reply at the delivered passage would raise that only to 62.13. The one-point floor is 66.20. The useful alternative is sometimes a passage the reader has **already paid to read**.

[Diagnostic plan](../FIG.md) · [Earlier reader](LYCHEE.md) · [Minimum-change proof](../THEORY.md#983-minimum-final-answer-changes-on-a-fixed-paid-route) · [All prices](../results/fig_cost.csv)

## Evidence in the existing purchase record

The primary made 1,536 expensive purchases on each queue of 2,048 questions. On the first queue, 16 of 26 hard requests received repeat purchases. The reader reached the right paragraph in 13 of those 16 and returned it in only eight. On the second queue, it reached the right source in 15 of 24 such searches and returned it in 13. Across **all** 246 repeat searches in each queue, it bought the right paragraph 173 and 166 times but returned it only 145 and 140 times respectively.

Use the answer key only for this calculation. Keep every paid location, reply and cost fixed. The following counts are the smallest number of final answers a perfect selector would have to change to meet **all four** quality thresholds. A dash means infeasible even with labels.

| Available alternatives in addition to the incumbent | First, strict | First, 1 point | Second, strict | Second, 1 point |
|---|---:|---:|---:|---:|
| Compact words on skipped questions, same address | — | — | — | 28 |
| Compact words on paid questions, same address | — | — | 49 | 12 |
| Both, same address | — | — | 46 | 12 |
| Initial proposal or any already purchased reply | 45 | **14** | 44 | **12** |
| Also compact words at the delivered and purchased addresses | 36 | 14 | 33 | 12 |
| All compact proposals on all eight addresses plus paid replies | 34 | 14 | 32 | 12 |

Only the fourth row can reach both queues' one-point floors by changing how the existing purchased replies and the single original proposal are compared, without computing alternative compact answers. The fractional lower bounds were 13.413 and 11.033 switches. With the earlier tuning-selected route in place of the primary, that menu is infeasible on both queues. The combined menu in the fifth row still admits 8 and 14 changes.

## How much opportunity is there?

The fourth menu contains an improvement in at least one of the two per-question scores on 110 and 106 requests. If we optimize F1 alone, it could gain at most 2.21 [1.72, 2.78] and 2.13 [1.56, 2.76] points. The ranges use 10,000 paired article draws conditional on the original purchased cells. Those changes could hurt source accuracy. The integer assignment above enforces the joint constraints. Neither calculation says which reply is right from its own evidence.

The study reproduced the original scores per article and checked all 27 feasible integer optima, including 26 certified by rounding the independent fractional bound. Keep the 21 infeasible tests. A follow-up should compare the forecast reliability of the **observed** replies and the cost of overruling the current one. Recheck every new option on fixed-depth policies, since their price could fall too.

[Purchases and their outcomes](../results/fig_parts.csv) · [Conditional F1 ceilings](../results/fig_paired.csv) · [Reconstruction](../experiments/fig.py)
