# Can we decide where to read after checking just one proposed answer?

**Yes on these two familiar queues.** Selecting a single location before the compact models predict the answer removed seven out of eight compact pairs. At the same 1,535 full reads for 2,048 questions on the second queue, four returned spans changed and F1 went from 85.37 to 85.39. The estimated change of +0.016 points [−0.164, 0.154] is small. This comparison does not establish exact equivalence or a time saving.

[Plan](../CHERRY.md) · [Count active inputs](../CHERRY-CHECK.md) · [When an answer can be omitted](../THEORY.md#997-when-an-answer-at-a-paid-address-makes-a-compact-prediction-unnecessary) · [Prior allocation](PANSY.md) · [Why the twofold threshold is unstable](SUNDEW.md)

## Two different decisions

1. **Which location should supply a tentative answer?** Keep both search estimates for all eight locations. Take the highest blended source probability. This step requires the retrieval and source models. No compact answer from another location is used in the primary rule.
2. **How likely are those words to be right if the location is right?** Compare possible endpoints and word choices at that single location. Estimate overlap from 80 measurements with coefficients fit on the first queue. The earlier rule included seven additional measurements that required compact forecasts at other locations. The opening priority is 1.5 times estimated missing overlap. Subsequent priorities and the choice of which answer to return are fixed.

The first queue contains 48 training articles. Its reported estimates use predictions made outside each question's fitting fold. The second queue contains another 48 training articles. The comparison is exploratory because both have been studied repeatedly.

| At 1,535 paid reads | First queue | Second queue |
|---|---:|---:|
| Compact candidates per model, before → after | 16,384 → 2,048 | 16,384 → 2,048 |
| Active passage tokens per model | 2,724,170 → 315,141 | 2,675,257 → 314,591 |
| Questions getting at least one full read | 1,368 | 1,354 |
| Additional full reads after the first | 167 | 181 |
| Replaced paid calls vs previous rule | 13 | 9 |
| Different source or returned boundaries | 3 | 4 |
| Answer F1 | 86.51 | 85.39 |
| Located source accuracy | 92.48 | 92.24 |
| F1 on late retrieval | 83.18 | 62.60 |
| F1 on late locator | 66.54 | 51.32 |
| Answer F1 of best fixed mixture at same work | 82.38 | 81.67 |
| Paired difference | +4.13 [3.28, 4.76] | +3.71 [2.63, 4.14] |

The work rows count actual pieces up to the input length limit. We include all 2,048 queries in each main score. Padding, question repetition, projection and the exact implementation of inference require a separate clock. The compact model still runs on all questions in the primary rule. The two score tables give its query lengths and the paid model's active lengths separately.

[First budget sweep](../results/cherry_tune_scores.csv) · [Second budget sweep](../results/cherry_check_scores.csv) · [First paired comparisons](../results/cherry_tune_paired.csv) · [Second paired comparisons](../results/cherry_check_paired.csv)

## How far does this support the claim?

At this allowance the one-point means pass on both queues. The corresponding competitor cost ratios are 2.080× and 2.001×. Neither queue meets the strict no-loss requirement. The second queue's eight-read reference has 86.15 F1. The change is −0.76 [−1.89, 0.22], with no observed change in source accuracy [−1.05, 1.10]. The 27 late-locator cases are especially uncertain at −0.39 [−19.68, 15.92]. Randomly reassigning the same depths loses 3.99 F1 [2.92, 4.97] in expectation.

Reprice all 131,316 fixed choices on each of 10,000 paired article resamples. On the second queue, the equal-work gain remains positive in all 10,000, the quality limits pass in 3,272, the twofold price limit holds in 3,620 and **86** meet both. The first queue has **391** joint passes. At 1,472 calls the new rule falls to 85.12 F1 on the second queue and misses its 85.15 floor. The earlier eight-candidate rule passed there. The read savings are fragile.

## Can we skip the compact answer altogether?

Only in certain cases. The [return proof](../THEORY.md#997-when-an-answer-at-a-paid-address-makes-a-compact-prediction-unnecessary) permits dropping the compact proposal after buying a full answer at its address, provided it was unnecessary to decide which calls to buy. The specialized rule matched all 32,768 reference decisions at fixed depths one through eight across both queues. It used no unbought replies. The primary method needs the compact word statistics before buying, so it cannot deduct that work.

On the second queue, postponing the compact forecasts until after purchase can reduce the count further to 690 using only the address features to bid. The answer falls to 84.27 F1. A locator-only bid uses 688 and reaches 84.35. Neither clears the requested floor. One address appears useful both for the proposal and for directing the expensive work.

[First joint counts](../results/cherry_tune_joint.csv) · [Second joint counts](../results/cherry_check_joint.csv) · [First omission audit](../results/cherry_tune_omissions.csv) · [Second omission audit](../results/cherry_check_omissions.csv) · [Reproduce](../REPRODUCE.md#oa-predict-the-opening-from-one-compact-answer)
