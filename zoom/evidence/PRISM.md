# What changes when we refine the field?

**The numerical answer converged much faster than the reader improved.** With the same fifteen types of reply, moving from 8 to 128 intervals cut the mean uncertainty about the optimum by 117 times. It saved 0.0125 reads per question. Overall F1 changed by −0.01 point. Observing more detail and computing more precisely are two different operations.

[Design](../PRISM.md) · [Derivation](../THEORY.md#659-a-finite-one-dimensional-domain-for-the-sequential-information-field) · [Executable policy](../THEORY.md#660-a-lower-approximation-one-can-actually-execute) · [Error bound](../THEORY.md#661-a-bound-on-the-gap-between-the-executable-and-upper-solutions) · [Reproduce](../REPRODUCE.md#gu-compare-numerical-resolution-and-the-information-in-a-reply)

## What is in this field?

A new question has eight possible places to read. A model predicts a winner among them and the chance of each reply at each location conditional on winning or losing. A full read contributes information before we decide if another will be useful. In the model each reply updates one number, a sum of the purchased passages' prior probabilities multiplied by their evidence ratios. The higher it is, the more likely it is that the winner has already been found. For each set of still unseen addresses we compute a function of this number. Its value describes how much the remaining reads can add after their prices. Its derivative describes the number of further reads under the comparison law.

With fifteen replies and the possibility of no observation yet, there are $16^8$ possible partial assignments, or 4,294,967,296. A grid with 128 intervals and 256 address sets allocates 33,024 entries. The numerical [program](../native/prism.cpp) also stores the positions of shifted coordinates and a real action at each useful entry. A complete instance with fifteen replies occupies about 1.82 MB in the measured build. The two counts do not measure speedup. Most of the possible assignments would never be visited. We cannot use the same grid for a whole book with millions of independently selectable addresses because the number of subsets still grows exponentially.

We keep an upper bound by drawing chords across neighboring values. For a lower bound we follow one of the two neighboring plans, including its future responses. The upper and lower values bracket the exact decision value mathematically, assuming the probabilities and conditional independence are correct. A positive gap between the chosen plan and the upper bounds of all other opening actions pins down the first choice. If the plans nearly tie, the actual actions may differ. The experiments use ordinary binary64 operations and a numerical check tolerance. They are separate from the real-arithmetic proof.

## A practical resolution curve

The three prior collections have 30,000 questions. Freeze the price of reading at 0.125 and both position premiums at eight. Grade the eventual quotation using the human reference. The **gap** is the upper value minus the value of the available strategy. It is measured in units of forecasted benefit after paying for reads. The fraction in the next column has gap at most 0.0001. A unique initial action requires a margin larger than $2\times10^{-10}$. The final columns give actual purchases, F1 overall and F1 on the 480 hard cases.

| Reply levels | Intervals | Mean gap | Within tolerance | First action pinned | Reads | F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | Exact binary recursion | 0 | 100% | — | 1.9068 | 84.673 | 55.274 |
| 2 | 128 | 0.0000544 | 85.21% | 76.68% | 1.9067 | 84.673 | 55.274 |
| 5 | 128 | 0.0000529 | 82.14% | 80.08% | 1.9026 | 84.746 | 54.940 |
| 15 | 8 | 0.0063313 | 37.06% | 77.84% | 1.9208 | 84.766 | 54.514 |
| 15 | 32 | 0.0006106 | 56.85% | 81.02% | 1.9093 | 84.766 | 55.287 |
| **15** | **128** | **0.0000540** | **81.54%** | **81.63%** | **1.9083** | **84.757** | **55.287** |
| 15 | Adaptive | 0.0000612 | 81.54% | 81.62% | 1.9084 | 84.757 | 55.287 |
| — | Read all | — | — | — | 8.0000 | 85.483 | 55.452 |

**Changing numerical resolution.** At fifteen levels, 1,457 purchase sets changed between 8 and 128 intervals. The adaptive rule used the first grid with a sufficiently narrow interval, taking 8 on 11,117 requests, 32 on 5,937 and 128 on 12,946. Of those reaching the last grid, **5,539 still exceeded the tolerance**. The largest residual was 0.002933. Against always using 128 intervals it changed 118 paths but only one purchased set. It cut the mean number of actions evaluated from 31,174 to 27,996, counting all attempts. Planning still required about 416,000 response lookups per question. The gap test alone cannot give a large saving here.

**Changing the response.** With the same price and premiums, fifteen categories versus the exact one-bit search gained 0.083 [0.017, 0.154] F1 point at a change of +0.0015 [−0.0164, +0.0194] reads. The lower strategy exceeded the forecasted value of both the exact binary search and the fifteen-category two-round decision on 11,774 questions. On 289 it was below even the two-round value. Those exceptions are possible for an approximation. The computed upper bound always covered both alternatives. Against the two-round decision the mean saving was 0.0294 [0.0192, 0.0398] reads, with F1 change −0.018 [−0.056, +0.017] point. The two-round method can batch its remaining purchases.

**Quality and cost.** The primary 128-interval method kept all four pooled averages within one point of exhaustive reading. The differences were −0.727 F1, +0.010 correct source, +0.836 late F1 and −0.165 hard F1. The first collection lost 1.863 hard points. In the pooled test the one-sided 1% endpoint was −1.567 hard points. The stronger quality criterion and the single-read budget both failed. The primary gained 0.202 [−0.031, +0.427] F1 point over the best fixed-count lottery for average F1 at equal mean cost. With the human-source forecast and its own fixed price, the fifteen-level method used 1.935 reads and scored 84.780 F1. No new method passed the stronger quality test. The earlier [five-bin source method](LANTERN.md) still does in this exploratory comparison.

[Forecast value](../results/prism_forecast.csv) · [Exact controls](../results/prism_exact.csv) · [Resolution](../results/prism_precision.csv) · [Refinement](../results/prism_refinement.csv) · [Quality and counts](../results/prism_summary.csv) · [Article totals](../results/prism_articles.csv.gz) · [Intervals](../results/prism_intervals.csv) · [Paired changes](../results/prism_paired.csv) · [Fixed mixtures](../results/prism_envelope.csv) · [Decision](../results/prism_decision.csv)

## How far did we push the calculation?

- On the first 256 design questions the fifteen-level mean gap at 256 intervals was 0.0000871 with uniform spacing and 0.0000174 with quadratic spacing concentrated near zero. The latter cost more actions per calculation, about 68,882 versus 50,507. On the first sixteen at 4,096 intervals the average fell to 0.000000136 with a maximum about 0.00000104. The 512- and 4,096-interval plans bought **the same sets on all sixteen**. They differed in order on nine. A single native instance at 4,096 intervals used 57.72 MB.
- The [deployed controller](../src/prism.py) with a callback over all 3,072 design questions reproduced its masked replay. The binary optimum fell in the calculated intervals under both forecasts at every tested evaluation resolution within rounding tolerance. In the primary forecast the mean binary loss against the exact solution at 128 intervals was 0.000000892. It bought different sets on thirteen questions and chose a different first action on 3,566.
- Computing the fifteen-level 128-interval policy across 30,000 questions and replaying its paid observations took about 63.65 CPU wall seconds. The 8-interval version took 4.00. The exact binary recursion took 0.76 using its own batched implementation. These are diagnostic timings on a shared device, excluding forecasts and new model calls. The adaptive evaluation used recorded decisions from each grid and has no separate deployment time. The [smaller trial](../results/prism_service.csv) measured its actual callback. The public verification checked 1,098 rows and totals.

[Design sweep](../results/prism_design.csv) · [Fine-grid checks](../results/prism_fine.csv) · [Exact small problems](../tests/test_prism.py) · [Evaluation](../experiments/prism_test.py)

Solving this particular equation more accurately is unlikely to halve the bill. The [next test](../CHIME.md) asks whether representing competition by a single continuous observation lets us solve a more appropriate decision problem at lower cost.
