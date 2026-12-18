# Can finer resolution recover more answers in the same number of words?

**Yes for the retained source intervals, with diminishing returns.** Keeping up to 128 distinct protected intervals instead of 24 put 21, 31 and 35 more complete answers on the 48, 112 and 224 word screens. Each paired 95% interval stayed above zero, including the three-width adjustment. The best direct methods still led at each width. Greater solver accuracy and more retained intervals are separate interventions.

[Question](../TARRAGON.md) · [Numerical test](../TARRAGON-RESOLUTION.md) · [Placements](../TARRAGON-PLACE.md) · [Scoring](../TARRAGON-GRADE.md) · [Selection](TARRAGON-SELECTION.md) · [Independent transfer](TARRAGON-ENGLISH.md)

## Three different ways to zoom

1. **Numerical precision** changes how closely we solve one equation. On the [adapted reader](BORAGE.md), 247,067,580 possible answer states across 7,830 questions gave 1,438,811 measurement groups. The [grouping theorem](../THEORY.md#969-exact-coarsening-of-a-field-over-source-intervals) preserves the relative prior inside each group. One update sweep changed 1,074 leading states relative to the fine $10^{-10}$ calculation. At $10^{-2}$ it changed six. At $10^{-4}$ it matched every leading state after 25.49 sweeps on average. These are agreements with a solver, with no reference to a human answer.
2. **Planning resolution** changes how many candidate intervals the planner retains from that solution. We merged equal source ranges after applying the wide boundary rule. For this comparison we fixed the reader, converged distribution, score, word limit, pointer and joint planner. The only change was the cap on retained intervals. This changes which ranges the planning algorithm can reward. It does not create new source evidence.
3. **Reading budget** changes what a user can actually see. Every row below is graded on all 7,830 Natural Questions requests. A hit means an entire annotated text alternative in the right positions. Up to three excerpts are allowed. The primary path preserves the earlier words and uses the wide guard. We count a displayed answer separately from whether the system chose it correctly.

| Complete answers | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Equilibrium, cap 24 | 2,228 | 2,482 | 2,722 |
| Equilibrium, cap 128, primary | 2,249 | 2,513 | 2,757 |
| Equilibrium, cap 384 | 2,254 | 2,523 | 2,766 |
| Development selection, trained | 2,261 | 2,519 | 2,768 |
| Strongest direct with nesting and wide guard | 2,285 | 2,522 | 2,771 |
| Strongest direct by width | 2,359 | 2,573 | 2,774 |

| Change from 24 to 128 in percentage points | Paired 95% | Simultaneous across widths |
|---|---:|---:|
| 48 words, +0.27 | [0.09, 0.46] | [0.05, 0.50] |
| 112 words, +0.40 | [0.19, 0.60] | [0.16, 0.65] |
| 224 words, +0.45 | [0.25, 0.65] | [0.20, 0.70] |

The mean gain was +0.37 [0.23, 0.52] points. Raising the cap again to 384 added a mean +0.10 [0.04, 0.17]. The latter gain at 48 words remained uncertain. Neither monotonic improvement per question nor a service speedup follows.

[Solver residuals](../results/tarragon_trained_eval_resolution.csv) · [Display counts](../results/tarragon_eval_screens.csv) · [Paired uncertainty](../results/tarragon_eval_paired.csv)

## Which part earned the gain?

We compared 520 policies per reader from the three display studies. We used 10,000 paired resamples of 6,930 normalized titles. Each direct comparison reselects its strongest rival within a draw and at each width. The primary is the full-temperature, equal-weight solution at cap 128 with joint placement. The trained selection used the warmer solution and placed the largest screen first.

| Primary versus | Mean change in points | 95% interval |
|---|---:|---:|
| Same settings, original reader | +3.00 | [2.58, 3.42] |
| Same settings, one sweep | +0.11 | [−0.03, 0.25] |
| Best direct, matched nesting and guard | −0.25 | [−0.47, −0.14] |
| Best direct by width | −0.80 | [−1.16, −0.53] |

The selected rule also trailed the broad comparison by 0.67 [0.42, 1.03] points. The broad direct winners broke the wide boundary rule on 2,476, 2,704 and 2,788 questions. The two later winners discarded earlier words on 3,772 and 3,652 questions. We keep them in the comparison. The matched direct comparison independently blocks the claim. A wide cue check alone cannot certify semantic negation.

## What did more visible answers cost?

At 224 words the primary showed 2,757 answers but only 1,252 whole supporting passages. A previously available nested planner showed 2,723 answers and **2,781** passages. The same gap was visible earlier, with 112 versus 319 passages at 48 words and 409 versus 1,489 at 112 words. At 224 the earlier planner exposed 929 correct literal decisions against 928 for the primary, using the same pointer. These outcomes motivated a [constraint that preserves every previously visible public passage](SAFFRON.md).

The [order correction](SORREL-ORDER.md) also illustrates the risk of optimizing an intermediate score. On the [trained reader](../results/sorrel_trained_eval_order_summary.csv) it reduced squared error on 7,093 pages and increased it on none. The leading exact proposal improved from 17.24% to 17.52%. The leading containment proposal fell from 21.81% to 21.48%. Retain this result even though the mathematical consistency guarantee holds. All these comparisons are exploratory.
