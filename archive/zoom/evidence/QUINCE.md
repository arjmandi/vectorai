# Can stronger fixed policies buy the same four quality guarantees more cheaply?

**Yes. On the second 2,048-question queue the cheapest qualifying mixture fell from 2.0915 to 1.5016 reads.** With no loss the figure fell from 2.4003 to 1.7693. The adaptive reader that matched all four qualities at two reads [in the earlier comparison](MANGO.md) now spends more than either fixed mixture. The 2× cost claim remains open. This comparison counts paid passages. It omits the different costs of preparing each ordering and does not measure a service.

[Protocol](../QUINCE.md) · [CSV repair](../QUINCE-METRICS.md) · [Cost certificate](../THEORY.md#978-the-price-of-matching-several-quality-constraints) · [First queue](../results/quince_tune_frontier.csv) · [Second queue](../results/quince_check_frontier.csv) · [Paired tests](../results/quince_check_paired.csv)

## How the control changed

On both queues we used the eight candidates actually returned by search. We kept all failures. We allowed fixed policies to order candidates from the specific question and to choose a response from the results they bought. Each policy must commit the same depth across questions. The earlier 1,764 fixed entries remain available in addition to

- 14 source estimates times eight rank adjustments, giving 112 orderings
- 30 possible cheap responses at the first address of each ordering
- eleven paid readers with eight positive depths and five score adjustments per ordering.

That makes 54,404 entries. Some give identical decisions. All 9,175,040 original-reader choices per queue matched both a second direct prefix calculation and the [earlier purchase implementation](YARDSTICK.md). For each article we keep a dictionary of identical binary64 outcome rows, including token and attention work. The programs rebuild the exact table before measuring anything. The first queue comes from articles used to fit several source estimates. Both queues are exploratory.

## Where the harder comparison matters

| Fixed depth or adaptive policy | Mean reads | Answer F1 | Source % | Low search F1 | Low locator F1 |
|---|---:|---:|---:|---:|---:|
| Eight original, reference | 8 | 86.15 | 92.24 | 59.29 | 51.72 |
| Best F1 with no paid read | 0 | 70.21 | 91.75 | 41.74 | 16.45 |
| Best F1 with one read | 1 | 85.50 | 91.75 | 50.19 | 21.83 |
| Best F1 with two reads | 2 | 86.74 | 92.87 | 61.21 | 36.45 |
| Earlier primary allocation | 0.5 | 83.03 | 91.70 | 42.21 | 14.22 |
| Earlier selected equilibrium | 2 | 86.44 | 92.58 | 60.59 | 51.72 |

On the second queue the same half-read policy beat the best fixed mixture at equal or lower work by **5.18 F1 points [3.75, 5.85]**. At two reads the measured difference was **−0.30 [−1.43, 0.30]**. The first queue gave +3.78 [2.52, 4.65] and −0.03 [−0.75, 0.38]. Each comparison selects the strongest F1 control again inside each of 10,000 paired article resamples. Spending half a read still falls below the second queue's 85.15 F1 floor and its two hard-case floors.

The two-read row with the best F1 still fails the locator check. Other fixed two-read policies qualify. A mixture is cheaper still. Its weights here are estimated with the evaluation outcomes, giving a deliberately strong retrospective comparator rather than a deployable recipe.

## What must change

| Queue | Quality margin | Cheapest single depth | Mixture | Maximum reads for a 2× gain |
|---|---:|---:|---:|---:|
| First | None | 3 | 2.7248 | 1.3624 |
| First | One point | 3 | 2.0249 | 1.0124 |
| Second | None | 2 | 1.7693 | 0.8846 |
| Second | One point | 2 | 1.5016 | 0.7508 |

The same optima held after removing all shortened paid readers. All four certificates agree with feasible costs within $10^{-7}$ reads. These bounds cover only the fixed entries above. Future alternatives could lower them. Use the unrounded values to decide a pass.

The rare group that determines the second result consists of 27 questions whose correct paragraph was in search but fourth or worse for the locator. The group is defined for auditing. It cannot be used to route a request. Disagreement about which paragraph to read is available before buying replies. Identifying that disagreement early is the next test.
