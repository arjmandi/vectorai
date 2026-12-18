# Both conditions held together in 80 of 10,000 resamples

**The equal-work answer gain held. The twofold quality claim was unstable.** The [PANSY selection](PANSY.md) on the second queue used 1,535 expensive calls on 2,048 questions. It earned +3.70 F1 [2.65, 4.12] against the best equal-work fixed mixture. The observed four one-point quality means passed, and the observed price ratio was 2.00090×. The two thresholds usually moved in opposite directions as we changed the articles. Of 10,000 resamples, 3,284 met the four quality floors and 3,620 had a high enough competing price. Only **80** did both. This is empirical sensitivity on familiar training articles. It is not a probability that the idea works elsewhere.

[Plan](../SUNDEW.md) · [Derivation](../THEORY.md#996-the-cost-of-the-best-competitor-can-change-at-the-same-time-as-our-quality) · [Policy chosen on the first queue](PANSY.md) · [Timing requirement](../GOALS-UPDATE.md)

## Why matching the average bill is a different question

At a given number of calls, the first comparison maximizes the competing answer F1. The second asks how many calls a fixed mixture actually needs to meet four floors. The reference answer and hard cases also move with the sample. Measuring the first contrast on resampled articles while holding the second price fixed would miss this dependence.

Here each row repeats the entire queue experiment. Each draw resamples 48 articles with replacement, reruns the allocator, and reprices all 131,316 fixed choices and their query-independent mixtures. Calls scale with the request count, rounded down, as in the original experiment. All 10,000 draws on both queues contained requests in both hard groups. The four floors use answer F1, accuracy of the source address and F1 on each of the two hard groups relative to eight calls per question. Quality and price columns count separate events. Joint counts require both events and a strictly positive equal-work F1 advantage on the **same** draw. That last advantage was positive in every draw for each row below.

| Queue | Calls at 2,048 | Four one-point means | At least twice as cheap | Joint | Positive range of tolerances |
|---|---:|---:|---:|---:|---:|
| First | 1,472 | 4,877 | 4,381 | 569 | 2,659 |
| First | 1,504 | 5,031 | 4,047 | 489 | 2,584 |
| First | 1,535 | 5,143 | 3,733 | 398 | 2,390 |
| Second | 1,472 | 2,520 | 4,305 | 107 | 521 |
| Second | 1,504 | 2,975 | 3,945 | 99 | 500 |
| Second | 1,535 | 3,284 | 3,620 | **80** | 446 |

For comparison the predeclared primary (which missed on the original second queue) met all three requirements in just 10 draws at 1,535. The previous raw and disagreement rules met them in 20 and 19. At zero loss the strict selection at 1,775 calls met all three in only 52 draws and failed on the observed second queue. On the first queue the selected one-point rule's individual floor counts at 1,535 were 9,662, 9,999, 9,993 and 5,289. On the second they were 6,386, 9,714, 8,100 and 5,340. Hard-case safety and overall answer loss both matter.

## How wide was the opportunity?

On the observed second queue, losing less than 0.77652 points is impossible for this rule at 1,535. Once the allowed loss exceeds 1.00307 points the cheapest competing mixture costs less than twice the adaptive policy. Between these two bounds there is a narrow region where the two goals coexist. The registered one-point standard happens to fall inside it.

| Second queue | Observed ratio | Middle 95% of ratios | Required loss, points | Maximum loss consistent with 2×, points | Median width, points |
|---|---:|---:|---:|---:|---:|
| 1,472 | 2.08654× | 1.32–3.30× | 0.95805 | 1.28574 | −1.22 |
| 1,504 | 2.04214× | 1.29–3.23× | 0.83552 | 1.14077 | −1.17 |
| 1,535 | 2.00090× | 1.26–3.17× | 0.77652 | 1.00307 | −1.13 |

A negative width means that **no shared tolerance** can make the allocation meet both requirements. We did not search this interval to redefine success. The one-point price on the second queue was 1.49970 calls per request, median 1.38091 over draws and 95% interval [0.94500, 2.37424]. The no-loss price was 1.73435 [1.07619, 2.89958]. The difference between the twofold and equal-work findings calls for improving answers and protecting errors when the full reader is right. Finding an allowance that just meets the observed means is inadequate.

## Checks and reproducibility

Two cost minimizations and three reverse problems per draw gave **100,010** programs across both queues, including their original records. Exact repetitions of the same four per-article totals at the same price were merged, leaving 86,164 distinct columns on the first and 87,395 on the second. Every solution includes a mixture of at most six policies and a dual inequality checked against the entire remaining panel. The maximum difference between the two bounds was below 5 × 10⁻¹⁴. Four solves needed the general solver after the specialized method declined to certify them. The independent solver agreed within 5 × 10⁻¹⁶ on the 40 cross-checks, including both originals. An early CSV verification failed because two inapplicable entries on the 1,775 rows were exported blank. Checking absent fields as blank restored exact agreement without changing the saved answers or counts.

The public numerical archives contain no question text or individual identifiers. They retain the replicated numerators, prices and solution witnesses. Public replay rebuilds the reported event counts and intervals. Recomputing the policies, allocation and all reduced-cost inequalities requires the original private ledgers. As in PANSY, the fit is held fixed across resamples. No real-time saving follows from counted calls.

[First event counts](../results/sundew_tune_joint.csv) · [Second event counts](../results/sundew_check_joint.csv) · [Second intervals](../results/sundew_check_intervals.csv) · [First prices](../results/sundew_tune_prices.csv) · [Second prices](../results/sundew_check_prices.csv) · [Optimizer](../native/sundew.cpp) · [Verification](../src/sundew.py) · [Rebuild](../REPRODUCE.md#ny-reprice-the-fixed-mixture-in-each-article-draw)
