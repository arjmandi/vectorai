# Can a shared reader improvement double the advantage?

**No, given these 47 recorded choices and their measured outputs.** Even a router that knew the outcome of every request in advance could gain at most **1.7755×** over the best eligible single service under the four quality conditions. This bound covers every common speedup of the reading step, up to making reading free. Giving the challenger free allocation decisions as well raised the ceiling to less than **1.786×**.

[Question](../UNION.md) · [Measured trial](COURIER.md) · [Proof](../THEORY.md#592-how-much-can-adaptive-choice-gain-if-the-competitor-can-also-change) · [Prices](../results/union_prices.csv) · [Maxima](../results/union_maxima.csv) · [Certificate](../output/union-frontier.json.gz) · [Reproduce](../REPRODUCE.md#fu-compare-to-the-fastest-eligible-reader-at-every-shared-reading-price)

## What this rules out

A faster reading kernel can be valuable for everyone. But the service to beat gets access to the same acceleration. It can also change. At the observed speeds the best service meeting the four point estimates paid 265.11 seconds. At about 3% of today's reading cost, checking all eight passages would become at least as attractive because that reader has a cheaper index and no separate locator.

| Reading cost retained | Best eligible service | Its seconds | Best possible routing, seconds | Advantage |
|---|---|---:|---:|---:|
| 100% | Earlier greedy with budget 320 | 265.11 | 149.32 | 1.775× |
| 3.0032% | Greedy and eight tied at the switch | 63.83 | 53.40 | 1.195× |
| 0% | Eight full reads | 40.59 | 40.14 | 1.011× |

All calculations use the same 30,000 questions. We let the challenger pick a different randomized mix on each of 237 blocks, giving it every outcome, cost and future question, free switching and only the cheapest index in each collection. It must keep **expected** mean answer F1, correct passage, late F1 and hard F1 within one point of eight reads in the pooled data. It need not satisfy that limit in each block. This makes its task easier than that of any real router confined to those block choices.

The best recorded-cost mixture uses 28 of the 47 choices. Two blocks require randomization in the supplied witness. Only overall F1 and hard-group F1 have positive prices in its lower bound. Making all allocation predictions and decisions free for the challenger cuts the optimum by only 0.85 seconds. At the measured price the twofold goal is **132.56 seconds**, leaving a **15.92-second** gap even with that extra subsidy.

## What changes with the menu and the grading rule?

Each row gives the highest possible speed ratio anywhere from zero to full measured reading cost. Allowing one lottery means the probabilities are fixed across all blocks. The last column also removes the challenger's allocation cost. The single-service benchmark always pays its own overhead.

| Measurements | Protected outcomes | One lottery | Choose per block | Per block, free decisions |
|---|---|---:|---:|---:|
| 14 recent | Mean and source | 1.011× | 1.061× | 1.065× |
| 14 recent | All four | 1.157× | 1.328× | 1.334× |
| All 47 | Mean and source | 1.160× | 1.457× | 1.466× |
| **All 47** | **All four** | **1.157×** | **1.775×** | **1.786×** |

Relaxing the quality condition can reduce the relative advantage. For example, at today's price the 47-way oracle improves from 149.32 to 137.12 seconds, but its benchmark improves even more, from 265.11 to 199.82. Dropping the difficult questions from the requirements therefore makes it *harder* to claim a twofold lead here.

## How can a few prices cover every speed?

For each recorded service keep the overhead fixed and multiply its reading seconds by a common fraction. Its price traces a line. Between consecutive changes of the cheapest qualifying line, compare that line with the cost line of **any fixed routing policy**. If the best single service costs at most a given multiple of that policy at the two ends of the interval, the same inequality holds between them. The result holds for every policy, including one chosen after learning the price. This is the [endpoint argument](../THEORY.md#592-how-much-can-adaptive-choice-gain-if-the-competitor-can-also-change).

We found a real interior maximum. For one lottery across all 47 choices under the ordinary mean and source conditions, the ratios were 1.000 at zero and 1.129 at full cost. They reached **1.160** when only **2.7804%** of the reading bill remained. Testing two endpoints alone would have understated the possible gain.

At each required price, the [checker](../src/union_bound.py) verifies both a mixture achieving the bill and prices for lost quality proving that no allowed mixture could do better. It checked **52 exact optima across 16 continuous comparisons**. The optimization program proposes the mixtures. Verification of the stored results requires neither an optimizer nor the original texts.

## Scope

- The [input audit](../results/union_alignment.csv) found no differences between the earlier and later question order, retrieved lists, reorderings, difficulty masks, reference source, source score or reference F1. The 33 earlier and 14 recent recordings include repeated implementations measured at different times. They are distinct priced choices on one workload.
- The scaled cost is `time_reader`, plus `time_probe` on the newer run. In the old run cropped reads are part of `time_reader`. The separate decision subsidy removes `time_decision` and `time_prediction`, plus `time_preselect` and `time_focus` where present in the earlier run. Indexing, retrieval, the locator, packing and other overhead remain charged.
- Exactness refers to the reported binary64 costs and individual grades, summed as integers. It gives no confidence interval for the next measurement. A different reader, new memory layout, decisions inside a block, a change to the quality targets or a hardware change that affects other stages can escape the bound. There is no general limit here on all possible field methods.
