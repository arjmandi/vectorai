# Can we predict what another answer will displace?

**One additional probability explained most of the dependence among competing answers at the group level.** In a reconstruction test, knowing the probability that *any* of seven passages beat the correct one, together with the seven individual probabilities, cut mean error from 0.497 to 0.125 percentage point. Estimating these probabilities on a new question was harder. The new reader kept the average F1 loss to 0.018 point using 3.323 of eight reads. The simpler source forecast achieved a larger saving with a larger loss, and neither met the joint one-read goal.

[Design](../CANOPY.md) · [Proof and counterexample](../THEORY.md#648-a-rival-that-can-displace-the-true-source) · [Earlier reader](BEACON.md) · [Training sizes](../results/canopy_fit.csv) · [Reproduction](../REPRODUCE.md#gq-predict-when-another-response-can-displace-the-true-passage)

## What is the extra information?

Two rivals might both look dangerous when the same unusual phrase appears. Adding their risks double counts that event. Assuming independence can miss it too. We modeled a set $R$ of rivals that would beat the correct answer, conditional on which passage is correct. Let $p_i$ be the chance of losing to rival $i$ and $B$ the chance of losing to anyone. Given these numbers, the joint distribution of the rivals is still ambiguous. We chose the distribution of maximum entropy consistent with them.

When $B>0$, set $r_i=p_i/B$. Solve the single scalar equation $t=1-\prod_i(1-tr_i)$ for its positive root, with the mutually exclusive case defined by a limit. Then the probability of the correct candidate surviving the rivals in $D$ is

$$
H(D)=1-B\,\frac{1-\prod_{i\in D}(1-tr_i)}{t}.
$$

If $B=0$ the candidate survives every set. If $t=0$ the formula reduces to one minus the sum of the $p_i$ in the set. [The implementation](../src/canopy.py) uses a polynomial that includes this limiting value. Replacing selection by continuous purchase probabilities gives a scalar potential, its gradient and the payoff change along any continuous path of purchases. In this experiment we evaluated the 256 discrete options for eight passages. We did not draw a picture or ask a large model to hallucinate numerical slopes.

## How well does the equation reconstruct hidden combinations?

Here we measured the actual eight probabilities by pooling observations with the same correct retrieval rank. The 945 requests without a retrieved correct source have no such rank. For each rank we predicted survival on all **119** subsets of two to six of the seven rivals and compared to their actual frequency. We averaged absolute errors over subsets and weighted rank groups by their sample counts. The same population provides both the eight inputs and the test frequencies. This isolates an approximation error. A model cannot see these answers at decision time.

| Dependence model | Selection sample, points | Evaluation sample, points |
|---|---:|---:|
| Assume no competing passage ever wins | 3.489 | 3.507 |
| Nest all events | 0.790 | 0.792 |
| Add separate risks, capped at one | 0.798 | 0.752 |
| Independent events | 0.575 | 0.497 |
| Extra probability, zero bisections | 0.325 | 0.277 |
| Four bisections | 0.204 | 0.124 |
| Eight bisections | 0.201 | 0.125 |
| Forty-eight bisections | **0.201** | **0.125** |

The average plateau hides exceptions. The maximum absolute error with 48 steps was 4.895 points on the evaluation rank groups. Also splitting by locator rank gave 0.153 mean error but a **46.9-point** worst discrepancy. The equation exactly matches individual frequencies and the total risk at convergence. Intermediate cases can differ. The counterexample in [§650](../THEORY.md#650-computing-the-field-without-dividing-by-a-vanishing-normalizer) gives two indistinguishable inputs with survival probabilities a full 50 points apart. Further precision in solving the equation cannot resolve that difference. [Reconstruction errors by group, depth and subset size](../results/canopy_survival.csv).

## What happened when we predicted the inputs?

We predicted the probabilities from the same cheap information as before. We fitted one law weighted by the F1 of the paid answer on the correct source and another by the complementary weight. In the 2,980 training cases with the source in the list, the chance of losing to at least one rival was 4.42% under the F1 weighting and 15.60% under its complement. The two distributions let a good answer and a poor answer from the same source face different risks. We also fitted an unweighted law shared between the two terms.

**The new bottleneck is agreement between forecasts.** For the shared predictive model, $B$ had to be moved into the interval from the maximum single risk to the capped sum on **64.04%** of correct-source cases, by 1.38 points on average across all cases. With the F1 and complementary weights these rates were 67.95% and 51.46%. On individual requests, the shared model's mean squared error for intermediate survival events fell from 0.026310 with independence to 0.026097 with the extra probability. That is a much smaller improvement than in reconstruction with measured frequencies. These predictions are scored on the true source for diagnosis. The action must average across every possible source.

[Probability forecasts](../results/canopy_prediction.csv) · [Utility forecasts](../results/canopy_forecast.csv) · [Fitting code](../src/canopy_fit.py) · [All settings](../results/canopy_search.csv.gz) · [Selected settings](../output/canopy-settings.json)

## Can we spend less and protect difficult questions?

We selected 60 policies on 3,072 design questions from 10,739 settings. All decisions used the same archived observations as [the preceding study](BEACON.md). The four columns of changes are in points relative to reading every passage. The absolute F1 column with the source requirement sets the score to zero whenever the returned source is wrong. Identifying the correct paragraph does not verify every claim in it.

| Selection | Reads | F1 on right source | F1 change | Source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|---:|
| Best singleton or decline, best worst score | 0.832 | 78.030 | −5.446 | −5.767 | −12.931 | −28.921 |
| Primary, selected for one read | 0.949 | 81.470 | −2.226 | −0.627 | −12.316 | −33.899 |
| Nested events | 2.186 | 83.149 | −0.644 | −0.160 | +0.915 | −2.541 |
| No rivals | 2.532 | 83.470 | −0.293 | +0.147 | −0.646 | −1.389 |
| Only five retrieval prefixes | 2.626 | 83.371 | −0.412 | +0.120 | −1.194 | −1.843 |
| All nine retrieval prefixes | 2.664 | 83.474 | −0.314 | +0.130 | −1.127 | −1.962 |
| Shared distribution | **2.783** | 82.910 | −0.831 | −0.803 | +2.597 | +0.755 |
| **Primary, separate distributions** | **3.323** | **83.787** | **−0.018** | **+0.113** | **−0.527** | **−0.607** |
| Independent events | 6.646 | 82.918 | −0.820 | −0.917 | +0.823 | +3.108 |
| All passages | 8 | 83.753 | 0 | 0 | 0 | 0 |

The clipped-sum model and the model without placement premiums both selected the fallback of reading eight. No singleton rule in the grid met the four quality requirements on the design sample. The other models chose their own prices and premiums. Comparing two of those rows includes the effect of those choices.

The primary method kept the cheap answer 291 times, opened one passage 15,657 times and opened all eight 5,234 times. It requested 593.69 wrapped tokens on average and matched 98.72% of the exhaustive reader's source-and-span choices. Its F1 on a correct source changed by +0.034 [−0.062, +0.130] points. Its ordinary F1 was 85.465. Its mean read count was 3.323 [3.154, 3.491]. The late and hard F1 changes had intervals [−1.222, +0.148] and [−1.618, +0.343]. These are central 95% intervals from 10,000 paired article resamples. **The simultaneous test and the one-read objective both failed.**

At the same work allowance, the best fixed-depth lottery for ordinary F1 trailed by only 0.091 point [−0.047, +0.227]. The primary method beat the shared law by 0.813 F1 point [0.666, 0.970] at a cost of 0.541 extra read [0.514, 0.567]. The primary method's one-read setting gained 1.894 points [1.312, 2.430] against the ordinary F1 lottery while losing 33.899 hard points relative to full reading. None of these comparisons includes serving time.

[Decision checksums](../results/canopy_decisions.csv) · [Selection](../results/canopy_selection.csv) · [All scores](../results/canopy_summary.csv) · [Article sums](../results/canopy_articles.csv.gz) · [Intervals](../results/canopy_intervals.csv) · [Right-source intervals](../results/canopy_grounded.csv) · [Pairs](../results/canopy_paired.csv) · [Fixed controls](../results/canopy_envelope.csv) · [Decision screens](../results/canopy_decision.csv)

The [public verification](../REPRODUCE.md#gr-repeat-the-two-article-bootstrap-comparisons-from-public-results) reproduced 1,596 rows from the preceding study and 1,590 from this one. The first run of this extra check rejected counts written as `10000.0`. The verifier now accepts integral decimal counts and tests this explicitly. No score, predictor, selection or trial file changed.
