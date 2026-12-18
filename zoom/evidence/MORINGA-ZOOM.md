# Can solving the layout problem more accurately recover the source words?

**Seventeen sweeps closed 90% of the average numerical gap, yet they added only 6, 4 and 6 complete answers at the three widths.** No additional correct named answer was delivered. The best equally protected direct methods still found 42, 67 and 44 more complete answers. These are exploratory tests on the same 7,830 Natural Questions pages and 6,930 normalized titles.

[Derivation](../THEORY.md#1017-a-certificate-for-multi-part-answers-at-three-resolutions) · [Layout](../MORINGA-LAYOUT.md) · [Scoring](../MORINGA-ZOOM.md) · [Proposals](KAPOK-BANK.md) · [Forecasts](KAPOK-PREDICTION.md)

## Two questions that give different answers

A reader supplies alternative short answers, each with one to six parts at exact word locations. A layout can show up to three excerpts on the same page. Its score is the predicted probability of containing a **whole** alternative at 48 words, plus the same quantity at 112 and 224. Retain every earlier word. Allow only original token boundaries. Protect every sentence marked under the wider cue rule. In the main condition keep the top answer when it could legally fit inside the smallest view. This pin was possible for 6,653 requests. The 1,177 others remain in every denominator.

The optimizer can put a larger fraction of a candidate's value on a component that is difficult to fit. Repeating that adjustment gives better **upper bounds** on the best attainable predicted score. Every reported lower bound is the value of an actual nested layout. The [screen grades](../results/moringa_eval_zoom_summary.csv) ask another question. Did a user actually see a complete answer at the annotated location? A different valid answer present on the same screen can earn that credit. The answer selected for delivery must separately be visible, pass its threshold and match an entire human alternative.

| Iterations | Mean displayed score, out of 3 | Mean remaining upper gap | Proven optimal | At most 0.001 from optimum | Layout calls |
|---|---:|---:|---:|---:|---:|
| 1 | 2.286571 | 0.021027 | 146 | 1,388 | 54,254 |
| 5 | 2.287940 | 0.005570 | 193 | 4,596 | 263,172 |
| 9 | 2.288003 | 0.003129 | 280 | 5,608 | 459,711 |
| **17** | **2.288044** | **0.002090** | **587** | **6,102** | **837,399** |
| Stop at tolerance or 17 | 2.288039 | 0.002512 | 165 | 6,102 | 420,476 |

The average gap shrank by 0.01894, while the feasible score increased by only 0.00147. Most of the progress narrowed the upper bound. The worst remaining 17-step gap was 0.10464. The score is conditional on an answer being in the proposed bank. The model assigned a mean 0.76189 probability to the outside choice before conditioning. Representing the conditional probabilities by integer mass changed them by mean total variation $1.25\times10^{-6}$. The certificates apply to that integer approximation, not the human annotations. [All 101 solver comparisons per panel](../results/moringa_eval_zoom_solver.csv).

## Where did the actual quotations change?

| Words | First sweep | Moved displays | Newly complete | Newly incomplete | Final complete | Best matched direct | Difference in points [paired 95%] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 2,296 | 1,499 | 10 | 4 | 2,302 | 2,344 | −0.54 [−0.94, −0.32] |
| 112 | 2,535 | 1,611 | 12 | 8 | 2,539 | 2,606 | −0.86 [−1.26, −0.57] |
| 224 | 2,765 | 1,374 | 9 | 3 | 2,771 | 2,815 | −0.56 [−0.90, −0.28] |

The paired gains against the first sweep were +0.077 [−0.013, +0.177], +0.051 [−0.064, +0.166] and +0.077 [−0.013, +0.166]. The mean gain was +0.068 [0.000, +0.141] points, with the unrounded lower endpoint numerically at zero. None clears the positive per-width requirement. Against the 1,459 equally protected nested direct policies, the mean difference was −0.651 [−0.959, −0.459]. Including all 2,378 direct controls, including independent views and weaker cue protection, raised the comparison counts to 2,510, 2,710 and 2,874. The wider comparison gave −2.052 [−2.433, −1.723] points on average. These comparisons use 10,000 paired normalized-title draws with reselection of each maximum.

The same-forecast control set led by 0.106 points on average [0.034, 0.212]. Giving the same solver only one contiguous run cost 5.38 points [4.88, 5.90] on average. Using the looser cue rule instead added 1.32 [1.06, 1.59]. That last contrast changes the protection. [Transitions](../results/moringa_eval_zoom_changes.csv) · [All levels and simultaneous limits](../results/moringa_eval_zoom_paired.csv).

## What could the user read?

| Words | Whole long evidence | Long and short from one annotation | Answers issued | Issued and correct | Named F1 | Best direct named F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 116 | 109 | 2,260 | 1,086 | 38.00 | 39.52 |
| 112 | 376 | 318 | 2,358 | 1,137 | 39.11 | 40.19 |
| 224 | 1,078 | 845 | 2,518 | 1,210 | 40.51 | 41.17 |

[The named comparison](../results/moringa_eval_zoom_answers.csv) is against other procedures that also have to show the answer. At the three widths 79, 105 and 126 of 198 required lists were fully visible. Only **one** required list was issued correctly at each width. Six short views were empty. They count as failures. No nested view lost a word. Integrity under the marker rule leaves semantic interpretation untested.

The [first execution](../results/moringa_eval_views.csv) took 1,298.80 seconds for the complete 348-policy placement menu, with 64.95 seconds inside the primary 17-sweep solver. The tolerance comparison uses the trace from the full sweep. It saved 416,923 layout calls in simulation and reached 2,301, 2,539 and 2,772 complete answers. No expensive language-model inference was skipped by this observation. Neither the timings nor the counts cover the original forecasting work.

The largest remaining opportunity is to recognize which candidate is supported and when to trust it. Tighter optimization around the present forecasts has little room to change the predicted score, and the same forecast still assigns probability to the wrong words.
