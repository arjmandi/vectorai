# Can we replace a decision grid by the time of a first event?

**An exact continuous solution and a better measurement of the first reply brought mean work down to 1.670 passages.** The previous finest decision grid needed 1.908. With the old fifteen-category measurement the continuous model actually needed **1.948**. The new observation accounts for most of the gain. The primary method stayed within one point of exhaustive reading on all four averages in each collection. Uncertainty on hard questions still exceeded the allowed loss.

[Protocol](../CHIME.md) · [Competition](../THEORY.md#662-recovering-a-competition-winner-from-independent-continuous-observations) · [Exact solution](../THEORY.md#663-an-exact-continuous-decision-field-with-finitely-many-slopes) · [Calibration](../THEORY.md#664-turning-one-paid-answer-into-a-time-and-checking-whether-the-model-fits) · [Replay](../REPRODUCE.md#gv-solve-for-a-continuous-competition-signal)

## A field with an exact answer between every pair of knots

Imagine each of eight passages has a hidden clock. The first clock to ring wins. If we give independent exponential clocks rates equal to our original forecast probabilities, each wins with that probability. We pay to see the reading of a chosen clock. Later choices need only the set still unread and the smallest time discovered so far. The earlier the observed time, the less likely any remaining candidate is to win. These are mathematical observations. Only the final service timer measures seconds on a device.

The expected remaining benefit is a convex, piecewise linear function of the chance that the winner has already been found, multiplied by the remaining rate. For one address, one piece describes paying and another describes stopping. For several, each next address transforms the slope changes of the smaller decision. In particular removing a fraction $1-r$ of the remaining rate moves each previous breakpoint $c$ to $c^{1/r}$, retaining the jump in slope. Add a line for immediate benefit less price and take the upper envelope over the possible next choices and stopping. We can therefore compute the exact mathematical value for **every** possible answer time using a finite list. The [implementation](../native/chime.cpp) uses floating-point arithmetic. The [independent checks](../tests/test_chime.py) also integrated the original equations directly in time.

For unrestricted search at the primary price, the initial solve used 255 nonempty subsets, about 3,998 candidate lines and 1,076 retained pieces on average, with at most nine pieces for any one set in these observations. The upper bound for the total is 6,561 pieces. The [service](../src/chime.py) rebuilds the unread part after each reply. In the actual replay it constructed about 5,642 lines per question. Holding the order fixed by expected benefit cost about 67 lines for all decisions together. Their decision loops took 3.96 and 0.25 seconds for 30,000 queries, excluding earlier forecasts, index construction and generation of new reader replies.

## How does a real answer become a clock reading?

The [classifier](../src/chime_fit.py) uses the visible evidence and **only the paid reply at this location** to predict a conditional chance $q_i$ that this passage wins. In the independent clock model, that probability equals $e^{-(1-p_i)t_i}$. Invert it to obtain a time. We also inverted the one-bit, five-bin and fifteen-category likelihoods from the earlier study. This changes neither the cheap priors nor the ultimate rule for choosing an answer from the passages purchased. The eight-read comparator uses all actual scores.

| Opening and subsequent decisions | Reads | F1 | Source % | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| No response before committing | 1.981 | 84.408 | 90.827 | 64.568 | 53.507 |
| Clock model with one score bit | 1.964 | 84.702 | 91.150 | 65.190 | 55.375 |
| With five score bins | 1.948 | 84.748 | 91.197 | 65.473 | 54.653 |
| With fifteen categories | 1.948 | 84.781 | 91.223 | 65.795 | 54.861 |
| Earlier 128-interval method with fifteen categories | 1.908 | 84.757 | 91.187 | 66.287 | 55.287 |
| **Clock model with direct probability** | **1.670** | **84.828** | **91.247** | **66.678** | **55.190** |
| Direct probability, fixed benefit order | 1.718 | 84.763 | 91.153 | 67.003 | 55.398 |
| Direct probability, fixed probability order | 1.692 | 84.907 | 91.357 | 65.219 | 53.990 |
| Direct probability, immediate gain | 1.624 | 84.367 | 90.873 | 66.124 | 53.746 |
| Always buy first, then full search | 1.859 | 85.549 | 91.297 | 67.104 | 55.190 |
| Read all | 8 | 85.483 | 91.177 | 65.451 | 55.452 |

All adjustable entries in the table target the exhaustive winner with the same price 0.125 and two position premiums of eight. At those prices the new direct probability saved 0.277 [0.236, 0.321] reads over the clock version with fifteen categories. Against the [previous 128-interval method](PRISM.md) it saved 0.238 [0.205, 0.272] with F1 change +0.071 [−0.024, +0.163] point. The full search and fixed benefit order bought different sets on 1,049 questions. The full search saved 0.0473 reads per question.

[Purchase costs and order receipts](../results/chime_actions.csv) · [Same-price comparisons](../results/chime_contrasts.csv) · [All scores](../results/chime_summary.csv) · [Paired article intervals](../results/chime_paired.csv)

## Where the forecast is wrong

At the address with highest prior win probability, the observed mean squared probability error fell from 0.06279 before the full read to 0.03589 after learning directly from its numerical reply. The earlier fifteen-category estimate achieved 0.04366. But across all eight candidate addresses, $\exp(-p_i t_i)$ averaged 0.908 rather than the predicted 0.5. In a separate diagnostic with access to every reply, the earliest inferred time matched the real winner on 28,178 questions. Five bins actually matched 28,362. The learned time is informative. It does **not** behave like a draw from the assumed race.

There is a clear reason to check this distinction. If a location gives no information and we always predict its prior, the inferred time is a constant at that prior. No increase in the precision of the inversion makes it a random exponential observation. The [next test](../FUSION.md) examines alternatives to the time interpretation. [Training](../results/chime_fit.csv) · [Design diagnostics](../results/chime_design.csv) · [Evaluation diagnostics](../results/chime_calibration.csv).

## How much work remains?

**Primary test.** On the same three 10,000-question collections from SQuAD training articles, the reader used 1.670 [1.578, 1.766] full reads on average. It kept the cheap answer 5,357 times, requested one full answer 18,432 times and bought all eight 1,731 times. It beat the best fixed-count lottery for average F1 at this allowance by 0.855 [0.655, 1.048] point. The lower 1% endpoint for change in hard F1 was −1.530 points. The permitted loss was one. The one-read goal and the stronger quality test both failed.

**Secondary tests.** After choosing among 14,220 settings on 3,072 prior design questions, the price and premiums of the chosen benefit order transferred to unrestricted search gave 1.566 reads with the four pooled losses within a point. It missed the hard threshold in two collections. Its one-read version used 0.971 and lost 25.37 hard points.

**A simpler lead.** Target the human source, require a first read, then ask only whether the current gain covers the price. With price 0.29730, late premium two and hard premium 32 this took 1.698 [1.622, 1.780] reads and scored 85.314 F1. Its changes against exhaustive reading were −0.169 F1, −0.100 source, +1.204 late F1 and +1.191 hard F1. All four pooled lower one-sided 1% endpoints passed at −0.369, −0.348, −0.839 and −0.555 points. It passed the four averages on all three panels. Compared with the best fixed-count lottery for F1 it gained 1.273 [1.070, 1.466] points. The corresponding benefit-order rule with optimal stopping also passed at 1.701 reads. These are exploratory leads among many comparisons on previously used questions. A new collection is needed to test them independently.

The public verification checked 4,958 rows and receipts. These are controlled replays. They do not measure throughput for multiple rounds of actual model calls. The target of twofold lower total inference time against the strongest competitive service is still open.

[Design search](../results/chime_search.csv.gz) · [Choices](../results/chime_selection.csv) · [Settings](../output/chime-settings.json) · [Article totals](../results/chime_articles.csv.gz) · [Intervals](../results/chime_intervals.csv) · [Fixed comparisons](../results/chime_envelope.csv) · [Decision](../results/chime_decision.csv)
