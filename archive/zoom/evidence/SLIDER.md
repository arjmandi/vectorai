# Can we change the precision after seeing what the reader returned?

**Yes, for agreement with a fixed exhaustive reader.** The same sample can cover every depth visited, including one chosen after seeing earlier answers and their cost. Applying separate 95% checks gave a probability from **14.54% to 15.26%** that some setting failed on these eight queues. The simultaneous construction brought each below **5%**. The calculation uses integer counts. This confidence is per queue over a new uniform sample.

[Plan](../SLIDER.md) · [Proof and assumptions](../THEORY.md#289-a-guarantee-that-survives-choosing-the-resolution) · [Exact counts](../src/slider_band.py) · [Service](../src/slider_service.py) · [Tests](../tests/test_slider_band.py) · [Rebuild](../REPRODUCE.md#bm-one-audit-for-all-reading-depths)

## A concrete choice

For **16,979 SearchQA questions**, suppose the user can afford at most 5% different locations from exhaustive scoring. Check 363 sampled questions in full and reuse their answers. Of those 363, as many as eight would be missing their full winner under the cheaper schedule. In expectation the complete bill is **3.66 passages per question**, including the audit. Tighten the requirement to 2%. Now only one exception is allowed in the sample. The expected bill is 4.98, including the 3.66 already purchased. At 1% it is 5.62. Reducing the limit below the strictest calibrated level is possible by completing all remaining reads. There is no assumption of a linear tradeoff between price and precision.

| Requested maximum different locations | Allowed exceptions in sample | Expected reads | Expected mean answer F1 |
|---:|---:|---:|---:|
| 787–848 | 8 | 3.66 | 36.92 |
| 719–786 | 7 | 3.76 | 36.93 |
| 654–718 | 6 | 3.87 | 36.93 |
| 590–653 | 5 | 4.01 | 36.94 |
| 526–589 | 4 | 4.17 | 36.95 |
| 455–525 | 3 | 4.36 | 36.95 |
| 381–454 | 2 | 4.61 | 36.94 |
| 301–380 | 1 | 4.98 | 36.92 |
| 169–300 | 0 | 5.62 | 36.90 |

This [entire price schedule](../results/slider_curve_test.csv) is valid together. The word “expected” averages over every possible selection of the sample. The 95% statement bounds the residual errors in the realized decisions. A more expensive setting can copy a mistaken answer. The low answer F1 illustrates the difference.

## What does the choice cost?

Mean reads per question over all integer caps from 1% to 5%, rounding endpoints down. Each cap has equal weight **within** a queue. Eight checks per question is exhaustive. All rules pay for the same random sample. The isolated column is valid if the user picks a single tolerance **before** the sample. It cannot safely support postselection. Equal depth uses the same local order and simultaneous construction but always takes the same number on unsampled rows. The stronger family correction spends the available failure probability across distinct exception counts after anchoring the strict end.

| Queue | N | Isolated | Equal depth | Family correction | Joint count | Always 1% |
|---|---:|---:|---:|---:|---:|---:|
| SQuAD | 10,570 | 1.99 | 5.97 | 2.24 | **2.13** | 2.65 |
| AdversarialQA | 3,000 | 4.75 | 7.74 | 5.17 | **4.98** | 5.71 |
| DROP | 1,260 | 4.98 | 7.92 | 5.23 | **5.11** | 5.59 |
| DuoRC | 1,499 | 4.79 | 7.72 | 5.07 | **4.95** | 5.42 |
| RACE | 646 | 5.33 | 7.66 | 5.57 | **5.45** | 5.91 |
| RelationExtraction | 2,122 | 2.25 | 5.31 | 2.40 | **2.33** | 2.65 |
| TriviaQA-web | 7,785 | 4.02 | 7.28 | 4.46 | **4.27** | 5.11 |
| SearchQA | 16,979 | 4.17 | 6.61 | 4.74 | **4.48** | 5.62 |

[All baselines, token counts, mean scores and checks](../results/slider_cost_test.csv). The joint approach used **2.17% to 5.42% fewer reads** than the stronger correction and **2.35% to 7.48% more** than knowing the tolerance in advance with this sample size. It also avoided the high cost of a separate correction for each of the 1,764 integer choices across the eight queues. The data support fewer than four reads on average for only two queues. A reader committed to a single 1% limit can instead take the smaller sample in the [earlier audit](WITNESS.md). The last column above holds sample size fixed for comparison.

## What is actually reusable?

The forecast changes after buying a better candidate. Each row moves down a nonincreasing sequence of offers. Knowing the sampled winners lets us derive prices for the rest. We never need the hidden answer key. Sampled answers are always repaired. When the user requests more precision, pay only for additional candidates. To reproduce an earlier view, filter the recorded candidates by its original price. The underlying information accumulates while the displayed answer can change.

In [one seeded causal replay per queue](../results/slider_service_test.csv), covering 43,861 questions and 78 distinct budget settings in aggregate, the forward sweeps required 222,339 separate passage replies. Reversing the sliders purchased **zero** more. Finishing all eight on every question required a further 128,549. Every displayed set and winner matched its reference calculation. All eight particular samples met their allowances. These are replayed purchases against immutable model replies. The service times in this file cover bookkeeping and table access, excluding the neural reader. Reusing saved answers is also available to a direct implementation.

## Why this works

Sort the full queue by the latest purchase needed for each question. Its schedule is frozen before sampling. The sampled positions in this order form a uniform string of zeros and ones of fixed weight. A cut leaving $d$ sampled exceptions has already repaired those $d$. Count the possible strings that would leave too many *other* errors at any cut. Count just the first failing corner to avoid duplication. Exact recursion and an independent path count agreed. On these traces, the worst-case probability for the main order is attained. A separate simulation used 5,000 assignments per queue. Observed frequencies fluctuate, including 5.48% for TriviaQA-web against a computed 4.995% probability. The proof uses the count.

Confidence bands for finite populations have a long history, including [Frey's simultaneous bands](https://doi.org/10.1016/j.csda.2009.04.020). We apply that logic to **remaining** mistakes after paid corrections and to the actual steps available to the reader. A covered limit of $r$ errors also bounds the drift of any fixed average of per-answer scores in [0,1] by $r/N$. It need not protect a subgroup smaller than $r$. The result requires fixed replies, including numerical tie rules and the same inspection order at every level. It does not cover future requests, comparing multiple policies using this sample, or selecting the most convenient of eight collection guarantees. We reused the transcripts in the earlier experiments.
