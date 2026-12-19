# Can we learn when another passage is worth its cost?

**Allowing for later choices improved the average value of the decisions, but the trained reader sometimes stopped even when the remaining passages were free.** All three option targets required the exhaustive fallback to pass the quality screen on the design sample. The version trained to predict error in the current answer used 2.67 passages. It missed the stronger quality test on the 30,000 evaluation questions.

[Plan](../SNELL.md) · [Threshold proof](../THEORY.md#668-learning-the-value-of-the-next-passage-when-outcomes-can-deteriorate) · [Regression loss](../THEORY.md#669-a-local-convex-loss-that-learns-the-entire-price-curve) · [What prediction errors cost](../THEORY.md#670-a-uniform-regret-bound-from-local-equation-errors) · [Reproduction](../REPRODUCE.md#gz-learn-the-value-of-an-option-to-continue)

## What can a zero-reward action buy?

Imagine a passage tells you only whether the next passage will help. Half the time the second read will earn a point, half the time it will lose a point. The first read by itself earns zero. A reader who pays for both every time also earns zero on average. A reader who pays for the second only when it helps gains half a point for 1.5 reads. Its break-even price is one third of a point. If the first read cannot disclose which case this is, the break-even price is zero. Identical final scores can conceal a different value of the intermediate information.

We proved how to learn this price from a signed change of reward and estimates of what future choices will be available. The next step is taken only if the expected value of its immediate and later opportunities covers the common price. On the finite tree tests, solving the local regression problem recovered the same optimum as a separate backward calculation. For the hindsight bound we also tested the exact price integral against enumeration of every stopping point on all 729 six-step paths with changes −1, 0 or +1. Neither check establishes the accuracy of a predictor learned on questions.

## What was measured?

Each question had a free answer and a fixed locator order for eight paid answers. All nonempty choices used the highest paid score. A training article could not supply a future prediction for itself in the outer fit. We used 3,072 training questions from 48 articles, including just 41 hard cases. A different 3,072 questions supplied the price and premiums. We compared 143,234 settings in 22 families and committed 154 choices under seven selection rules. The 60 fitted sets of eight trees or tree ensembles occupy 2,372,663 bytes in compressed form. All recorded packed predictions and reloads matched the training implementation across 4,055,040 checks.

The evaluation groups are the same three prior 10,000-question SQuAD training panels. Before grading, we committed every decision in order, counted each requested passage and checked the bill. A separate path replay used all answers for the price comparison. No time ratio for neural inference follows from this experiment.

### Average effect over prices

For each fully recorded path we integrate the gain over the free answer, minus the price of each action, over all nonnegative prices. The exact integral is a sum over steps. For a realized gain $y$ and an effective cutoff $q$, the term is $yq-q^2/2$. Here $q$ is the smallest predicted threshold from the beginning through that step. We compare columns **within a row**, since the units of the three outcomes differ. This table uses zero premiums for the two difficult groups throughout.

| Reward | Immediate change | Mean change to end | Option value | Hindsight upper limit |
|---|---:|---:|---:|---:|
| Human F1 and correct source | 0.00898 | 0.00283 | 0.00950 | 0.03123 |
| Protect against individual losses | 0.01005 | 0.00346 | 0.01072 | 0.03000 |
| Match the full answer | 0.12361 | 0.03516 | 0.12434 | 0.22031 |

The option fit did better than both those controls on these three areas. An in-sample continuation fit on the protected target reached 0.01075. The differences are descriptive. A small gain in an area need not help at the particular low price needed to retain quality. The column on the right chooses the stopping depth after seeing all grades. No deployment had that information.

[All areas and free-price actions](../results/snell_area.csv) · [All curves at 74 prices](../results/snell_prices.csv.gz) · [All fits](../results/snell_fit.csv)

### What happened at a chosen price?

Each change below is in percentage points relative to exhaustive reading, which returned 85.483 F1 and 91.177% correct source. The late and hard measures use 1,244 and 480 questions respectively.

| Design choice | Reads | F1 change | Correct source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| **Primary protected option, fallback** | **8** | **0** | **0** | **0** | **0** |
| Same model, maximize F1 under one | 0.958 | −1.289 | −0.077 | −8.393 | −31.984 |
| Same model, maximize worst outcome under one | 0.975 | −5.527 | −0.040 | −1.940 | −11.869 |
| Current error, one price | 2.672 | −0.620 | +0.193 | +0.208 | −0.972 |
| Current error, compulsory start | 2.089 | +0.147 | +0.177 | −0.081 | −1.958 |
| Current error, separate prices | 1.940 | −0.370 | +0.193 | −0.081 | −2.167 |
| Earlier human-source clock | 1.698 | −0.169 | −0.100 | +1.204 | +1.191 |

**The primary reader saved nothing.** With the original one-point design requirements, 19 of 22 families fell back to the full eight. Only the current-error variants found partial policies. The single-price version passed the four pooled averages at 2.672 [2.515, 2.834] reads. Its one-sided 1% endpoint for change in hard F1 was −2.088 points. The permitted loss was one. Its mean F1 also fell behind the fixed-count lottery at the same work by 0.282 [0.126, 0.442] point.

The protected option targeted at one read and selected for mean F1 beat a fixed-count lottery by 2.661 [2.171, 3.114] points at 0.958 reads. Its loss against the full reader on hard questions was 31.984 [26.842, 36.936] points. Selecting for the worst of the four losses cut this failure but cost more than four further points of mean F1. Intervals are central 95% resamples of articles, except for the explicitly one-sided endpoint. No selection adjustment was made for the many secondary comparisons.

**What went wrong?** Without group premiums the fitted protected option stopped after an average of 6.71 reads even at price zero. A zero estimate forces an early stop. Yet the full answer can recover every positive protected deficit by construction. The price model can therefore disagree with its own training goal. We derived a [second equation](../THEORY.md#671-a-balance-law-for-the-recoverable-deficit) that starts from this constraint and [planned its test](../RESERVE.md) before opening these evaluation scores.

[Design sweep](../results/snell_search.csv.gz) · [Design decisions](../results/snell_selection.csv) · [Frozen choices](../output/snell-settings.json) · [Service checks](../results/snell_actions.csv) · [Scores](../results/snell_summary.csv) · [Article totals](../results/snell_articles.csv.gz) · [Intervals](../results/snell_intervals.csv) · [Fixed comparisons](../results/snell_envelope.csv) · [Paired differences](../results/snell_paired.csv) · [Decision](../results/snell_decision.csv)
