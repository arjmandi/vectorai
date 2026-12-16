# Can we choose the right two passages before reading them?

**Predicting the human source was the most economical way we tested to stay within one point on four measures.** It used 2.167 full reads per question across three familiar 10,000-question collections. The best lottery among 27 fixed-depth readers needed 7.387 to clear the same four requirements in expectation. Almost half the requests in our primary experiment needed a single read. A plan capped near one read *on average* did poorly on questions where the locator put the correct source last or near last.

[Recording plan](../BEACON.md) · [Decision plan](../BEACON-FIT.md) · [How the field works](BEACON-DESIGN.md) · [Why an oracle can do more](SIGNAL.md) · [Replay](../REPRODUCE.md#gr-repeat-the-two-article-bootstrap-comparisons-from-public-results)

## What the reader knew

The question and the passage index supply eight candidates with a prior rank, estimated quotation and score features. A second model sees only the cheap features available at this stage. It predicts where a full reader will find its best answer and how likely that answer is to agree with the cheap quotation. The [equation](../THEORY.md#643-a-forecast-for-all-sets-of-passages) combines the forecasts. Its solution chooses any set of full reads in one scan. When buying nothing, the system keeps the cheap quotation. Otherwise, among the answers it bought, it returns the one with the highest paid score. It never consults a hidden answer to decide what to buy.

The primary method learned to match the eight-passage reader. A control learned to predict the human source instead. Both used the same learned chance of matching the cheap quotation conditional on the nominee winning. The settings were [selected](../results/beacon_selection.csv) on 3,072 design questions after fitting on another 3,072. Earlier studies had examined the three evaluation collections. They consist of SQuAD training articles and the underlying readers have SQuAD-family training. This limits conclusions about transfer.

## What happened on all 30,000 questions?

All changes in this table are **percentage points relative to reading all eight**. That reference achieved 85.483 token F1, 91.177% correct source, 65.451 F1 on 1,244 late cases and 55.452 F1 on 480 hard cases. Late means the true source was fourth through eighth by retrieval. Hard means it was fourth through eighth by the locator. The groups can overlap. A pass requires each of the four changes to be at least −1.000, as well as mean work at most one read for the full claim.

| Decision | Full reads | F1 change | Source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| Locator alone | 0 | −22.062 | −3.573 | −29.917 | −44.872 |
| First retrieval result | 1 | −8.856 | −10.157 | −54.454 | −37.604 |
| Largest score gap, retrieval | 1.386 | −4.273 | −4.823 | −46.014 | −30.725 |
| Largest score gap, locator | 1.565 | −0.372 | −0.373 | −7.762 | −19.001 |
| Primary, selected for a one-read budget | 0.959 | −2.208 | −1.327 | −19.481 | −35.243 |
| Locator scores plus match forecast | 2.136 | +0.020 | +0.110 | −0.608 | −2.765 |
| **Human source forecast** | **2.167** | **−0.929** | **−0.207** | **+0.169** | **+0.024** |
| **Primary, full-winner forecast** | **2.480** | **−0.999** | **−0.343** | **+0.653** | **−0.840** |
| Always buy at least one | 2.534 | −0.497 | −0.530 | +0.971 | −1.012 |
| Require immediate gain | 2.643 | −0.237 | −0.073 | −0.965 | −2.666 |
| No position premiums | 2.894 | +0.055 | +0.107 | −0.990 | −1.713 |
| **Any of five retrieval depths** | **3.047** | **−0.023** | **+0.080** | **−0.804** | **−0.556** |
| Read all | 8 | 0 | 0 | 0 | 0 |

**The primary claim failed.** The source forecast passed the four quality limits separately in each of the three collections. The primary method failed at least one quality limit in the first two. Its pooled F1 passed by just 0.0008 point. It kept the cheap answer 5,254 times, read one passage 14,332 times and read all eight 2,965 times. It requested 442.23 wrapped verification tokens per question on average versus 386.29 for the source forecast and 1,471.19 for exhaustive reading. These amounts exclude the index, retrieval, question encoding, locator, predictor, transfer and batching. Any time saving requires a new live comparison.

[All results and depth histograms](../results/beacon_summary.csv) · [Quality and cost screens](../results/beacon_decision.csv) · [Per-article sums](../results/beacon_articles.csv.gz)

## The role of estimation error

We drew 10,000 paired article resamples within collections, retaining the 154 original article groups as the sampling units. Intervals below are central 95% bootstrap intervals. The stronger combined decision uses five one-sided 1% tails.

| Quantity | Primary method | Human source forecast |
|---|---:|---:|
| Mean reads | 2.480 [2.324, 2.640] | 2.167 [2.029, 2.308] |
| F1 change | −0.999 [−1.156, −0.842] | −0.929 [−1.098, −0.766] |
| Source change | −0.343 [−0.492, −0.196] | −0.207 [−0.367, −0.049] |
| Late F1 change | +0.653 [−0.248, +1.608] | +0.169 [−0.694, +1.038] |
| Hard F1 change | −0.840 [−2.619, +0.934] | +0.024 [−1.120, +1.274] |

The source forecast saved 0.313 [0.291, 0.340] reads over the primary method. Their F1 difference, primary minus source, was −0.070 [−0.176, +0.035] points. Both fall short of the stronger quality screen. At a one-read budget, the primary method's hard F1 loss was 35.24 [30.80, 39.77] points. This is too large to explain by the uncertainty visible here.

The learned winner distribution attained a mean multiclass Brier score of 0.1556 compared with 0.1597 for the human source forecast and 0.1681 for the locator softmax. Smaller is better. The full-winner model's top candidate won 88.91% of requests. The locator softmax's top candidate won 89.10%. The model predicted a 49.305% cheap quotation match on average. The observed value was 49.330%. A good mean or a better probability score for the full winner does not necessarily mean a better decision about a human answer.

[Intervals](../results/beacon_intervals.csv) · [Paired differences](../results/beacon_paired.csv) · [Calibration](../results/beacon_calibration.csv)

## Why the comparison changes with the objective

1. **Meet all four goals at minimum cost.** A fixed-depth plan chooses how many to read in advance. It may still use each question's retrieval, locator or learned order to choose *which* passages. Include the cheap answer for zero reads and allow a lottery across all 27 plans. The exact pooled optimum mixes the first seven of the learned order 61.277% of the time and eight reads otherwise. It costs **7.387234** and uses the entire one-point hard allowance. This is a joint comparison with subgroup protections. [Exact bound](../output/beacon-fixed.json) · [Independent arithmetic check](../src/beacon_bound.py) · [Mixture](../results/beacon_mixture.csv).
2. **Maximize ordinary F1 at equal mean cost.** Allow the best fixed-depth lottery up to each observed read count and reselect it in every resample. Relative to this alternative the primary method loses **0.557** points [−0.733, −0.381]. The human source method loses **0.315** [−0.483, −0.149]. The locator-based alternative gains **0.650** [+0.505, +0.801] but fails on hard questions. At its much smaller one-read setting the primary method gains **1.714** [+1.243, +2.141] while losing 35 points on hard cases. The alternative in this second comparison is free to sacrifice the hard group. [All equal-cost results](../results/beacon_envelope.csv).

The [continuous field](BEACON-DESIGN.md) gives an efficient decision rule and a way to interpret it. A direct scan attains the identical value. These tests do not establish an independent advantage from numerical integration. They identify a large difference between choosing for the average and choosing to protect a specific group.

## Could a smaller instruction work?

When restricted to the original five depths, the learned two-option policy used the first retrieval result or all eight. Under the original service's archived outcomes it needed 3.104 reads and missed the late limit by 0.380 points. The three-option policy also allowed the locator. It needed 2.959 and missed by 0.0019 points. All five options needed 3.047 and passed the four observed quality requirements. These fixed instructions and fallible forecasts differ from an [informed sender](SIGNAL.md) allowed to choose between instructions specific to a visible rank, length and public random draw.

## Replay audit

The new pass recorded **240,000** complete candidate responses and evaluated 480,000 quotations. The 30,000 candidate lists, locator orders, initial answers and full final answers were identical to the earlier service. At intermediate depths the new common table gave 7, 6 and 7 different source-and-span coordinates at depths one, two and four respectively. Different coordinates sometimes have identical grades. The common table supplies the comparison for arbitrary sets. The suffix `_live` uses the original recorded prefix grades and the same new decisions. No routing method was timed by this rescore.

The [article-only verification](../experiments/reader_replay.py) reproduces the summary scores, cost totals, paired resamples and comparisons from the public sums. It does not expose the original questions. [Observation receipts](../results/beacon_observations.csv) · [Prefix comparison](../results/beacon_grades.csv) · [Grading receipts](../results/beacon_receipts.csv) · [Earlier pilot correction](../BEACON-CORRECTION.md).
