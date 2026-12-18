# Which competitors set the cost of a repeat answer?

[Plan](../MACADAMIA.md) · [Omission proof](../THEORY.md#1013-when-a-fixed-control-can-skip-the-compact-reader) · [Full archive check](../experiments/macadamia_check.py) · [Earlier prices](../results/mint_check_costs.csv)

**A strong two-call competitor on queue two beats the eight-call reference on all four means.** A one-call control can nearly match the mean answer yet lose 29.88 points on hard cases. Comparing to just eight calls or just a one-call average gives the wrong answer to the cost question.

We rebuilt the 131,316 fixed policies on each familiar 2,048-question queue and checked a shorter implementation of eight active competitors. The 48 article totals for each policy agree on all six answer and source measures to within $3\times10^{-14}$. This is an exploratory archive replay with fixed replies. The service clock is still required.

## Why these eight?

| Policy | Full calls | Answer F1 | Source | Late retrieval F1 | Late locator F1 |
|---|---:|---:|---:|---:|---:|
| Compact product at the highest source score | 0 | 70.21 | 91.75 | 41.74 | 16.45 |
| Original reader at that location | 1 | **85.50** | 91.75 | 50.19 | 21.83 |
| Stronger protection for later candidates | 1 | 81.40 | 86.72 | 58.26 | 47.51 |
| Adapted reader using a box match | 1 | 83.80 | 89.79 | 57.30 | 44.37 |
| Two candidates fixed before reading | 2 | 86.34 | 92.58 | 62.30 | **57.78** |
| Second candidate chosen after reading | 2 | **86.77** | **93.21** | **64.63** | 55.17 |
| Peak probability with a compact fallback | 1 | 84.50 | 90.87 | 56.54 | 41.28 |
| Expected overlap with a compact fallback | 1 | 84.87 | 91.16 | 59.01 | 39.49 |
| Eight reads, reference | 8 | 86.15 | 92.24 | 59.29 | 51.72 |

The [second queue](../results/macadamia_check_fixed.csv) has 77 late retrieval and 27 late locator questions. The first, second and sixth entries maximize answer F1 in the archive at their depths. Several entries supply the least-cost mixtures. The third minimizes the worst deficit among one-read policies, which is still 5.52 points. Of the [15,972 settings at depth two](../results/macadamia_check_front.csv), 207 qualify within one point and eight meet all four strict means. No fixed policy at depth zero or one qualifies. A mixture can use a fraction of each depth.

The same winners do not hold everywhere. On the [first queue](../results/macadamia_tune_fixed.csv) the conditional two-read policy achieved 86.02 answer F1 and 53.89 hard F1. The [overall depth-two leader](../results/macadamia_tune_front.csv) achieved 87.05 answer F1. These measurements do not show generalization to new collections.

## An advantage we can give the direct reader

For the peak-probability rule, the paid and compact answers draw on the same address for 1,955 first-queue cases and 1,953 second-queue cases. On those requests, even a perfect overlap with the compact answer could only tie the score of the paid words. The paid answer wins ties. Skipping compact prediction left every decision unchanged. Only 93 and 95 compact locations respectively remain. The related expected-overlap competitor splits credit and can prefer the compact text at an already purchased site. It needs its forecasts.

A second question remains for live use. Writing all the contextual states for compact fallback can still be expensive even if the fallback is rare. Compare eager storage and reconstructing the required states on demand, counting both. Retain the faster competitor if quality qualifies.
