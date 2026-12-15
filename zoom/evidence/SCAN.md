# Can we afford to locate a possible answer everywhere?

A reader that only verifies one paragraph can still spend time predicting a possible answer in each of eight. Reducing the number of these early scans saved computation. It also made some correct sources impossible to quote. We then allowed a first scan to redirect the remaining ones.

[Initial plan](../APERTURE-DEPTH.md) · [Second purchase](../SECOND-SCAN.md) · [Proof and implementations](../THEORY.md#165-scanning-as-a-survival-problem-with-a-finite-outside-option)

## Two prices for different operations

The first price is for **locating** a possible quotation in one of eight passages. Charge actual context tokens for the initial span predictor. A first location is mandatory. The second price is for **verifying** a proposed answer. The 112-token label below applies to this second reader's mean input price. It is not a cap on all computation or the final answer's length.

Fit a distribution over where the correct passage first appears, retaining a ninth possibility for absence. A survival equation yields the probability it lies beyond a prefix. It can be solved exactly by sums. After a first paid observation, update the probabilities and decide how far to go. The matched blind control pays the same initial scans but hides their evidence from the purchase rule.

| SQuAD replay, 10,570 questions | Locations | Scan tokens | Answer F1 | Source hit | F1 on late sources |
|---|---:|---:|---:|---:|---:|
| Eight locations | 8.00 | 1,370.78 | 83.30 | 89.51 | 54.87 |
| One advance choice | 2.53 | 400.17 | 82.91 | 88.88 | 43.67 |
| Two stages, no update | 2.52 | 400.16 | 82.70 | 88.67 | 46.95 |
| Two stages, observed update | 2.51 | 400.15 | 83.17 | 89.09 | 51.84 |

A **late** source is the annotated paragraph at retrieval rank four through eight. There are 440 such cases. A different **difficult** group uses rank four through eight *after* the inexpensive span predictor. These subsets can overlap. The two-stage buyer's difficult-group F1 was 16.40, compared with 15.68 for scanning all eight at this same verification budget. Full verification of all eight is a different comparator.

Against the matched blind version, the observed update gained **0.47 answer points [0.32, 0.63]** and **4.89 [2.89, 6.95]** on late cases. On the latter, it brought the correct source into reach 10.00 points more often. Against eight locations it still trailed by 0.13 points overall [−0.40, +0.13]. On 3,000 adversarial questions its answer score was 23.22 versus 23.04 blind. These are exploratory follow-ups to a known evaluation.

[First purchase](../results/scan_test_selected.csv) · [Second purchase](../results/rescan_test_summary.csv) · [Paired differences](../results/rescan_test_diff.csv) · [Adversarial transfer](../results/rescan_adv_summary.csv)

## Numerical detail versus an additional observation

At prior logits $a_i$ and an update $d_i$ purchased from the first observations, follow

$$
\dot p_i=p_i(d_i-\langle d,p\rangle),\qquad p(t)=\operatorname{softmax}(a+td).
$$

The final probabilities have an exact direct formula. We compared it with approximations to this update using the same evidence, including the same number of initial locations. The [resolution table](../results/rescan_test_grid.csv) reports changes relative to the direct solution.

| Steps | Different plans | Different answers | Answer F1 |
|---:|---:|---:|---:|
| 1 | 2,944 | 928 | 82.63 |
| 4 | 810 | 282 | 83.15 |
| 16 | 336 | 125 | 83.17 |
| 64 | 82 | 49 | 83.18 |
| 256 | 16 | 9 | 83.16 |
| 1,024 | 7 | 4 | 83.17 |
| 65,536 | 0 | 0 | 83.17 |
| Direct | 0 | 0 | 83.17 |

More precise computation reproduces the chosen probabilistic model. That is different from acquiring new evidence. In the [full live service](FOCUS.md) two-stage buying and its blind counterpart took 40.82 and 41.00 seconds, respectively. A one-stage alternative took 40.02. The case for the second look is better placement of the available work, with little change to total time at this setting.
