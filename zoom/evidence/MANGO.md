# Can we buy half a read per question and protect the hardest cases?

**The allocation works at a low budget. The answers are still too weak.** At half a paid passage per request the primary policy scored 83.03 F1 against 77.72 for the strongest query-independent mixture in this experiment. The gain was **5.31 points [4.04, 5.93]**. The required minimum was 85.15. On 27 requests with low locator rank, the score fell to 14.22 against 51.72 for the full reader.

[Open-queue plan](../MANGO.md) · [Answer risk](../MANGO-RISK.md) · [Budget](../MANGO-WORK.md) · [Decision theorem](../THEORY.md#976-worst-conditional-answer-and-regret-over-two-passage-forecasts) · [Allocation theorem](../THEORY.md#977-the-first-decision-can-require-a-bundle-of-reads)

## What was available before buying a read?

We used the [same two sets](PEAR.md) of 2,048 different questions and their actual eight search results. The first collection had 2,177 passages and the second 2,020. No correct source was inserted and no retrieval failure was removed. All methods could use the earlier locator, the [MAPLE forecast](MAPLE.md), and a [SUMAC model](SUMAC.md) trained with a supplied source and rival. The compact models still run on the eight results. We count each new joint 12-layer run on a passage as a purchase, including a shortened one.

The primary zero-read reply maximized its lower expected positional overlap across two competing predictions for a single source. The policy compared the value of keeping that answer with the probability that a longer list included the right source. It chose all reading depths **before** opening any paid answers. The proof bounds the error in distributing work using these forecasts. It cannot certify the forecasts themselves. The second queue's largest optimization gap across 4,320 allocations was 0.233 divided by 2,048, under 0.012 percentage points of surrogate value.

## What reached the user on the second queue?

| Policy | Mean reads | Answer F1 | Source % | Low retrieval F1 | Low locator F1 |
|---|---:|---:|---:|---:|---:|
| Eight original, reference | 8 | 86.15 | 92.24 | 59.29 | 51.72 |
| Minimum within one point | — | 85.15 | 91.24 | 58.29 | 50.72 |
| Best fixed zero by F1 | 0 | 70.08 | 91.55 | 40.81 | 13.32 |
| Primary | 0.5 | 83.03 | 91.70 | 42.21 | 14.22 |
| Best fixed one by F1 | 1 | 85.37 | 91.55 | 48.42 | 14.27 |
| Best fixed two by F1 | 2 | 86.59 | 93.07 | 55.42 | 32.39 |
| Selected equilibrium | 2 | 86.44 | 92.58 | 60.59 | 51.72 |
| Selected single step | 2 | 86.29 | 92.53 | 59.29 | 51.72 |
| Selected direct, also overall choice | 2 | 86.77 | 93.31 | 61.34 | 45.26 |
| Cheapest qualifying fixed policy | 3 | 87.00 | 93.31 | 61.17 | 52.56 |

On the primary run 1,093 requests stopped before any full read, 69 received at least two, and the rest got one. It improved on the same budget shuffled between requests by 8.20 points [7.05, 9.28]. The 77 low-retrieval and 27 low-locator cases are defined by the position of the correct paragraph in two different rankings. These audit labels are never supplied to a policy.

On the first queue, choosing from each architecture by the four quality requirements led to two reads on average in every case. The selected equilibrium policy uses the MAPLE peak span for cheap stops, with a different source rule from the primary. It met all four second-queue means with no loss versus eight. It gained 0.29 answer points [0.10, 0.52] over eight and 1.15 [0.28, 1.99] over a shuffled budget. It **lost 0.16** [−1.11, 0.43] against the best equal-count mixture. The unrestricted choice made on the first queue preferred a direct model that missed the hard floor on the second.

## Why this fails the twofold test

Fixed depth alone would overstate the advantage. We offered 1,764 fixed entries, including duplicate decisions, all ten cheap choices and all eleven paid widths. The cheapest query-independent mixture meeting all four mean targets took 2.4003 reads under no loss and 2.0915 allowing one point. The selected equilibrium reader took two. Those ratios are 1.20× and 1.05×. The [earlier selective service](../results/pear_summary.csv) achieved the one-point floors here at 2,062 calls, or 1.007 per question. That is an adaptive comparator. Further fixed starting orders could lower the mixture cost too.

A retrospective scan found a one-read policy meeting the one-point means at 85.71 F1. It used the single-step model and an adapted paid reader. Its settings were learned by inspecting this second queue. We do not promote it to a held decision. The corresponding retrospective no-loss minimum was 1.25 reads. This is a reason to investigate why the chosen cost doubled between selection and the cheapest working alternative.

All confidence intervals use 10,000 paired article draws from 48 articles. The comparison reselects the best fixed score at each depth and recomputes the mixture at the draw's adaptive mean cost or less. All 10,000 draws were defined for both hard groups. These training articles and prior outcomes are familiar. No pass on another collection follows.

## What did a proposal cost?

The second queue's precomputed [MAPLE inputs](../results/yew_check_inputs.csv) recorded 6.55 seconds of preparation, 2.59 seconds of search and 2.33 seconds of forecasting. [SUMAC on the eight results](../results/mango_check_forecasts.csv) processed 16,384 candidates and 2,675,257 token positions per model. The equilibrium run took 12.31 seconds and comparing all ten conditional choices added 4.05. [Computing the whole grid of budgets](../results/mango_check_budget.csv) took another 0.83 seconds. These stages ran under different loads and reused stored intermediate states. We did not combine those timings into a service claim. A production candidate must avoid making every compact comparison on every result.

[Selection](../results/mango_tune_summary.csv) · [Second queue](../results/mango_check_summary.csv) · [Paired draws](../results/mango_check_paired.csv) · [Mixture certificates](../results/mango_check_floor.csv) · [Replay](../src/mango_replay.py) · [Tested source code](../native/mango.cpp)
