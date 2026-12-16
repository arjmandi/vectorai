# Let the first answer change the next purchase

**An observation after one paid read improved both accuracy and cost in the primary comparison.** Across the same 30,000 questions, the two-stage policy saved 0.543 reads [0.490, 0.595] and gained 0.291 F1 point [0.200, 0.382] against the earlier policy that forecast the full reader's choice and committed to its entire purchase in advance. Even one bit from the first paid answer made a difference. The goal of averaging at most one read while preserving all four scores remains open.

[Plan, controls and related research](../LANTERN.md) · [Expected value and resolution](../THEORY.md#651-what-can-one-initial-read-tell-us-about-the-rest) · [Earlier experiment](BEACON.md) · [Design choices](../results/lantern_selection.csv) · [Replay](../REPRODUCE.md#gs-buy-the-first-response-for-its-effect-on-the-next-decision)

## How the second decision works

The cheap reader proposes a passage and quotation. A model predicts how likely each of eight passages is to win after full reading. Another estimates how a **single** new response would look if the checked passage were the winner or a loser. Before paying anything the system compares keeping the original answer to all eight possible first checks, including the predicted value of being able to act on their replies.

For example, consider three equally likely winners. A first read costing 0.30 that tells us nothing makes it worthwhile to read all three at a total cost of 0.90. If an equally promising first read perfectly reveals whether it wins, we stop in one third of cases and buy two more in the rest. We still always find the winner, at an expected cost of 0.70. Estimating which passage will win and estimating which one will teach us something are different predictions.

In the fitted model a first observation changes all other candidates' posterior weights by the same factor. Buy the remaining passages whose updated weights exceed the price. This has an exact solution, given these distributions and a single additional round. The assumption excludes information that reorders the remaining passages. The real forecast can be wrong. [Training](../results/lantern_fit.csv) · [Native calculation](../native/lantern.cpp) · [One-reply interface](../src/lantern_search.py).

## What did we gain by changing resolution?

This table keeps the predicted full-winner probabilities, price 0.125 and both position premiums at 8. Only the detail of the first **observed** response changes. One state hides the observation completely, so decisions can be committed in one batch. The binary signal reports whether the paid strength score is at least nine. Five states use score bins. Three states encode disjoint, overlapping or exactly matching quotation boundaries. Fifteen combine score and boundaries.

| Observable detail | Mean reads | F1 | Source % | Late F1 | Hard F1 | Predicted net value |
|---|---:|---:|---:|---:|---:|---:|
| None | 1.981 | 84.408 | 90.827 | 64.568 | 53.507 | 1.27759 |
| One score bit | **1.933** | 84.676 | 91.103 | 65.362 | 55.170 | 1.29026 |
| Three boundary patterns | 1.987 | 84.416 | 90.823 | 64.737 | 53.795 | 1.28018 |
| Five score bins | **1.929** | 84.743 | 91.173 | 65.846 | 54.792 | 1.29427 |
| Fifteen combinations | 1.938 | **84.775** | **91.207** | **66.178** | **55.417** | **1.29594** |
| Read all eight | 8 | 85.483 | 91.177 | 65.451 | 55.452 | — |

The final column measures weighted agreement with the exhaustive reader minus the price of reads. It can exceed one because of premiums. It is not a probability. The score partitions form a nested sequence with 1, 2, 5 and 15 states. Boundary overlap alone is a different partition. On every request at every one of 74 prices, the model value weakly increased under every tested refinement to numerical tolerance. At the selected price the full refinement had strictly higher model value than hiding the response on 13,434 questions. The one-bit signal did so on 9,879.

At the same price and premiums, the 15-state reader saved 0.044 [0.011, 0.076] reads against hiding the observation. It gained **0.366** [0.276, 0.460] F1 point and **1.910** [0.371, 3.667] hard points. Compared with just a score bit, the extra detail gained only 0.098 [0.034, 0.166] F1 point and cost 0.005 [−0.011, +0.020] additional reads. Most of the saving against the earlier 2.480-read winner predictor thus involved choosing a different operating point. The benefit of observing a finer reply can be much smaller than the difference between separately optimized policies.

[Observed and predicted values](../results/lantern_resolution.csv) · [Price curves](../results/lantern_curve.csv) · [Paired intervals](../results/lantern_paired.csv)

## How close are we to one read?

We fitted the response models on 3,072 training questions. We used another 3,072 to select 180 settings among [29,007 candidates](../results/lantern_search.csv.gz). We then compared those settings plus the five constant-price variants. The 154 evaluation articles came from earlier SQuAD training experiments. No policy was fitted to these three evaluation collections. Differences below are percentage points relative to eight reads. Late means fourth through eighth by retrieval and hard means fourth through eighth by the locator.

| Design choice | Reads | F1 change | Source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| One-read allowance, full-winner model | 0.970 | −1.546 | −0.583 | −14.692 | −32.731 |
| Conditional frequencies only, winner model | 1.655 | −1.481 | −0.517 | +2.727 | +0.115 |
| Source forecast, fifteen categories | 1.819 | −1.040 | +0.023 | +2.389 | +0.623 |
| **Always read the estimated source first, then adapt** | **1.851** | −0.286 | −0.223 | +2.507 | +0.569 |
| **Primary, full-winner model** | **1.938** | −0.709 | +0.030 | +0.727 | −0.035 |
| Most likely full winner first if buying | 1.938 | −0.712 | +0.023 | +0.711 | +0.132 |
| Full winner, one bit, reselected price and premiums | 1.942 | −0.036 | +0.140 | −0.797 | −3.613 |
| **Source forecast, five score bins** | **1.956** | −0.711 | +0.183 | +2.051 | +0.616 |
| Raw locator weights, fifteen categories | 2.029 | +0.205 | +0.343 | +0.075 | −2.225 |
| Earlier source estimate, one batch | 2.167 | −0.929 | −0.207 | +0.169 | +0.024 |
| Earlier winner estimate, one batch | 2.480 | −0.999 | −0.343 | +0.653 | −0.840 |
| Simple confidence stop after likely full winner | 5.545 | +0.072 | +0.107 | +0.343 | −1.399 |

**What the primary method spent.** There were 5,336 free quotations, 17,207 single purchases and 7,457 second rounds. Among the latter 2,313 ended up buying all eight. The paid total averaged 343.86 wrapped tokens, 142.35 in the first round and 201.51 in the next. The model expected 1.894 purchases and made 1.938. Only 620 of 24,664 first purchases differed from the leading full-winner nominee. Restricting the first read to that nominee changed mean work by 0.0007 [−0.0010, 0.0024] reads in favor of optimizing it. That leaves little evidence here for the extra work of considering every possible opening.

**What passed.** The primary method stayed within one point on each pooled measure. It missed the hard threshold in the first collection. Its 95% interval on pooled hard F1 change was [−1.214, +1.167] points. The one-sided 1% lower endpoint was −1.444. It failed both the simultaneous quality test and the one-read objective. The five-bin **source** variant passed the four point estimates on each collection and the stricter pooled quality screen. Its one-sided 1% lower endpoints were −0.891, +0.010, +0.706 and −0.842 points. It cost 1.956 reads [1.837, 2.080]. This is a secondary comparison among many measurement choices. The stated uncertainty controls five criteria for one specified reader, without correcting for selecting a preferred reader after evaluation.

**What the controls say.** The primary method gained 0.148 [−0.070, +0.383] F1 point over the best fixed-depth lottery for ordinary F1 under the same mean work allowance. The mandatory source-first variant gained 0.783 [+0.547, +0.987]. It passed the four point estimates in each collection but its hard lower endpoint of −1.230 fell outside the stronger test. The one-read setting gained 2.179 [1.750, 2.587] over a fixed-depth lottery and still lost over 32 points on hard cases versus reading all eight.

**What the model missed.** For the full-winner primary setting it expected about 5,486 first responses in the highest score band with an exact quotation match. It observed 4,900. The two-state version expected about 4,158 answers below the score threshold and observed 4,218. The strongest scores appear too often in the model. Forecast error, rank changes after a response and a second round that still buys several passages limit this design.

[Settings](../output/lantern-settings.json) · [Choice receipts](../results/lantern_decisions.csv) · [Calibration](../results/lantern_calibration.csv) · [Full results](../results/lantern_summary.csv) · [Article sums](../results/lantern_articles.csv.gz) · [Uncertainty](../results/lantern_intervals.csv) · [Fixed-depth comparisons](../results/lantern_envelope.csv) · [Decision checks](../results/lantern_decision.csv)

The public replay reproduced 2,522 rows and 72 earlier no-observation summaries. The policy tests replaced every unpurchased reply with a missing value and checked that the choices did not change. These are counts from recorded model responses. Processing a second batch, running the decision model and building the index still cost time. The experiment does not demonstrate a factor of two against the best measured service.
