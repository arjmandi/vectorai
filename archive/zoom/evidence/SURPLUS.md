# When should we ask the model again?

**When searching for evidence, asking selectively beat the best combination of fixed reading plans by 0.65 F1 points at equal generation time.** With the relevant passages in hand, a single wide read was faster and scored higher on average. The value of the short first call depends on how much uncertainty it can remove.

[Design and related work](../SURPLUS.md) · [Test plan](../SURPLUS-PRICE.md) · [Derivation](../THEORY.md#561-a-field-for-the-value-of-the-next-answer) · [Decisions](../results/surplus_decisions.csv) · [Scores](../results/surplus_scores.csv) · [Intervals](../results/surplus_effects.csv) · [Replicate](../REPRODUCE.md#ff-decide-which-generated-replies-to-buy)

## Find the evidence

On each of 1,366 questions we started with up to 256 words, then chose among stopping, going straight to 1,536 words or buying 512 words with a plan for what to do next. We already had [separate Qwen replies](JURY.md) at each width. We replayed the decisions in order, hiding every as-yet-unbought reply from the policy. Each cost is the sum of recorded generation times for the purchased replies. This measures a component of the service and excludes retrieval, planning, training and serving overhead.

| Search policy | Calls per question | Seconds | Final F1 | Any decline |
|---|---:|---:|---:|---:|
| Short only | 1.00 | 2.19 | 29.97 | — |
| Widest only | 1.00 | 8.80 | 30.66 | — |
| Short and middle | 2.00 | 5.67 | 32.30 | 9.44% |
| All three | 3.00 | 14.48 | 33.72 | 17.94% |
| Fitted stop threshold after the opener | 1.84 | 5.79 | 32.28 | 9.66% |
| Commit after the opener | 1.79 | 5.55 | 33.01 | 8.64% |
| One cutoff for the last call | 1.78 | 5.56 | 33.11 | 8.71% |
| **Choose among continuation plans** | **1.81** | **5.54** | **32.86** | **8.64%** |

The last row charged 0.30 F1 points per second in the decision, one of two prices specified in advance. It bought 2,469 calls instead of 4,098. It stopped immediately on 332 questions, skipped the middle on 68, chose the middle only on 166 and committed to all three on 11. On 789 it let the middle result decide. Only 58 of those 789 led to buying the final answer. The wide view was purchased 137 times overall. Having an additional answer sometimes harmed the choice. On 118 questions at least one change reduced word overlap with the reference.

**The comparison changes the size of the gain.** Against three calls the ratio was 2.61×, with a loss of 0.86 points. Resampling the 19 books gives a descriptive 95% interval of 2.48–2.74× for the ratio and −1.67 to −0.14 points for F1. The observed loss fits the one-point target, but we cannot rule out a larger loss on fresh books.

Among the seven nonempty fixed subsets of calls, the [least costly mixture](../results/surplus_minimum.csv) within one point of 33.72 required 8.28 seconds. Against this stronger comparison the ratio falls to **1.49×**. Allowing alternative display scorers reduces it to **1.39×** against 7.68 seconds. These comparisons choose the best fixed mix with access to aggregate grades, while the evaluated policy never sees the held-out work's grades.

At exactly 5.54 seconds, the best seven-plan mix spent most of its time on short plus middle. It scored 32.21. The adaptive gain of **+0.65 [0.14, 1.37]** survives adjustment for ten planned contrasts. With [other scorers included](../results/surplus_mixtures.csv) the descriptive gain is +0.53. A price chosen after seeing this table could look much better. For instance, one cutoff at 0.50 points per second used just 4.61 seconds for 32.722 F1, barely 0.004 points inside the target.

## Supply the correct evidence

On 464 questions in the same books, we supplied one, two or four marked passages. We averaged over the 12 distinct paths per question. This is a separate task, with one F1 point charged per second. It shares questions with the search task.

| Given passages | Calls per question | Seconds | Final F1 |
|---|---:|---:|---:|
| One passage | 1.00 | 1.48 | 13.25 |
| All three calls | 3.00 | 7.25 | 30.11 |
| Choose among continuation plans | 1.98 | 4.92 | 29.86 |
| **Four passages immediately** | **1.00** | **3.58** | **30.16** |

The policy went straight from one to four passages in 5,178 of 5,568 simulated paths. Paying for the opening answer had little purpose here. At equal time the difference from the best fixed mixture was **−0.36 [−0.97, −0.01]**. A service that can see which kind of request has arrived should be able to skip the opener.

## What did the mathematics contribute?

The [integral](../THEORY.md#562-exactly-what-threshold-error-costs-across-prices) converts wrong stopping thresholds into the exact expected cost of buying too often or too rarely over a price interval. That identity explains why an error on an expensive call can count more. The [empirical test](../results/surplus_final.csv) found no clear gain for weighting errors by duration over either ordinary regression or separate cost and benefit forecasts. Against committing after the opener, the extra option to decide later changed realized F1 less time charges by −0.14 [−0.36, +0.02] points in search and +0.03 [−0.02, +0.15] with supplied evidence. Much of the gain can be achieved by the simpler decision.

We used one outer holdout per book and additional inner holdouts for training scores and decisions. The intervals for the planned contrasts use 20,000 paired book resamples with fixed model predictions, recomputing the best fixed mixture in every draw. For the descriptive three-call differences, use [per-book totals](../results/surplus_works.csv) for `option_4` and `fixed_3_7_single` and the same resampling weights, without the ten-way adjustment. The books have been used for several earlier studies. These estimates need confirmation on an independent collection. A [verification error](../SURPLUS-RESTART.md) interrupted the initial fit before evaluation. The complete fit was restarted.
