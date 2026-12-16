# Does it help to choose again after every paid answer?

**A fixed order with adaptive stopping came close to the full search.** On 30,000 questions the two policies bought different sets only five times. The exact search visited 703 states per question on average. Following predicted benefit order and optimizing only when to stop took 79. Both missed too many hard questions.

[Protocol and comparison with prior work](../TRAIL.md) · [One-number update](../THEORY.md#654-a-scalar-information-state-for-any-sequence-of-paid-observations) · [Value derivative](../THEORY.md#655-a-differential-equation-for-stopping-and-a-safe-elimination-test) · [Replay](../REPRODUCE.md#gt-decide-after-each-complete-observation)

## What is the extra flexibility worth?

If the full reader's choice is the only latent winner and each paid answer supplies a conditionally independent signal about whether it wins, a response changes every *unread* candidate's probability by the same factor. The [exact program](../native/trail.cpp) works with the unread set and this scalar. It tries each first passage with the possible responses, and solves the continuation again after each purchase. The derivative of the future value with respect to the scalar gives the expected remaining reads under a reference response law, times the negative price. This is one concrete link between a field and the cost of obtaining information.

Keep the development-selected price 0.037163, premium 2 for a late retrieval position and zero premium for a low locator rank throughout this table. One bit reports whether the paid score reaches nine. The objective rewards finding the exhaustive winner with the specified premiums, then charges the price per passage. All but the last row use ordinary observations. The ideal signal reveals whether the purchased answer wins. Only that last row knows the truth.

| Allowed decision | Predicted value | Predicted reads | Actual reads | Paid rounds | Different sets from full search |
|---|---:|---:|---:|---:|---:|
| One batch | 0.993559 | 1.964 | 1.964 | 0.945 | 4,865 |
| First reply and one batch | 0.996941 | 1.925 | 1.942 | 1.240 | 1,992 |
| Fixed probability order | 0.996992 | 1.917 | 1.924 | 1.924 | 1,598 |
| Fixed benefit order | 0.997397 | 1.909 | 1.916 | 1.916 | **5** |
| **Full search after every reply** | **0.997397** | **1.909** | **1.916** | **1.916** | **0** |
| Ideal disclosure | 1.050058 | 1.182 | 1.190 | 1.190 | 8,739 |

The full search saved **0.0263** [0.0168, 0.0366] reads versus two rounds. Its change in average answer F1 was +0.0024 [−0.0187, +0.0243] point. On average, paid rounds increased by 0.675. Of the 30,000 questions, 1,572 accepted the free answer, 19,648 bought one passage and 1,583 bought all eight. Dynamic ordering improved forecasted net value over benefit order by about 0.00000009 per question. That number is specific to the fitted model and selected price. The model values weakly increased on every example as the policy class expanded, within the numerical check. A much stronger observation can still matter. Switching to perfect disclosure raised forecasted value by 0.05266.

[Fixed-price results](../results/trail_fixed.csv) · [Paired article intervals](../results/trail_paired.csv) · [Bound for perfect disclosure](../THEORY.md#656-bounding-the-value-without-solving-the-entire-observation-tree)

## Which policies retained quality?

On 3,072 prior design questions, 28,440 settings yielded 144 decisions under six rules. The primary method just met the design limit of losing one point on hard cases. It lost 3.551 on the 480 hard cases in evaluation, with 95% article interval [−5.531, −1.750] and a loss in each of the three collections. Differences below are percentage points versus reading all eight. Late means the correct source ranked fourth through eighth by retrieval. Hard means fourth through eighth by the locator. The prices and premiums are allowed to differ here.

| Decision on 30,000 questions | Mean reads | F1 change | Correct source | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| Winner search, one-read allowance | 0.968 | −1.570 | −0.613 | −13.890 | −30.538 |
| Winner search, primary | 1.916 | −0.033 | +0.137 | −0.544 | **−3.551** |
| Source search, optional first purchase | 1.943 | −0.808 | +0.043 | +1.455 | +0.387 |
| Source search, always buy one | **1.8221** | −0.235 | −0.177 | −0.394 | +0.510 |
| Most likely source, then immediate benefit, one bit | 1.8222 | −0.246 | −0.183 | −0.386 | +0.431 |
| Same procedure with five score bins | 1.8453 | −0.177 | −0.093 | +2.702 | +0.439 |
| Same procedure with fifteen categories | 1.8452 | −0.190 | −0.110 | +2.975 | +0.601 |
| Earlier two rounds with source and five bins | 1.956 | −0.711 | +0.183 | +2.051 | +0.616 |

The mandatory source search beat the best fixed-count lottery at the same work allowance by 0.904 [0.684, 1.103] F1 point. It also spent about 969 search states per question. The simple one-bit source rule evaluated 2.80 successive states and used three additional purchases in 30,000 questions. It commits to the leading source, then considers only the immediate gain. The full search plans the future consequences of an observation. Neither rule passed the stronger quality checks accounting for article uncertainty. For instance, the fifteen-category variant's lower one-sided 1% endpoint was −1.096 hard points. Among the ordinary reduced-work comparisons here only the earlier [two-round source method](LANTERN.md) passed those checks. These are familiar evaluation panels and all secondary results are exploratory.

## Does the one-read target look attainable?

With ideal disclosure during a purchase, the two selected controls cost 1.024 and 1.028 reads. Both passed the four pooled quality averages. Their one-read settings used 0.9945 and 0.9944 and failed on F1 by 0.074 and 0.085 points beyond the permitted loss. These are examples from the specified forecast and pricing family. They do not prove an impossibility for other models. The ideal signal upper-bounds optimized *model value at a fixed price*. It does not bound F1 or account for human judgments the winner forecast never tries to predict.

All ordinary actions were committed before the [privileged diagnostics](../results/trail_ideal.csv). Unbought responses were also masked in tests. The native solver visited at most 9,151 states for the primary procedure including repeated solves. The public replay verified 3,796 checks. No new passage model ran during evaluation. Planning, sorting, device utilization and extra serial calls can outweigh a small reduction in reads. The [next test](../PRISM.md) varies numerical precision and observation detail separately at fixed costs.

[Search records](../results/trail_search.csv.gz) · [Selected settings](../results/trail_selection.csv) · [Rules](../output/trail-settings.json) · [Purchase records](../results/trail_choices.csv) · [Scores](../results/trail_summary.csv) · [Article totals](../results/trail_articles.csv.gz) · [Uncertainty](../results/trail_intervals.csv) · [Fixed-count comparisons](../results/trail_envelope.csv) · [Decision](../results/trail_decision.csv)
