# Can one yes/no instruction tell us how far to read?

**Just barely at an average of one passage. Even a perfect binary instruction falls short at 0.9 passages.** On the same 30,000 questions the ideal receiver can achieve 0.938 full reads using the locator's returned rank, the quotation's length class and one noiseless bit. With three possible messages the minimum drops to 0.372 reads. The decision about how many passages to buy uses just the visible features, a shared random draw and the message. The reader still uses the question to generate the answer. The sender in this calculation already knows how every answer scored.

[Plan](../SIGNAL.md) · [Earlier information bound](CHANNEL.md) · [Cost of each code](../results/signal_costs.csv) · [Transmission errors](../results/signal_limits.csv) · [Proof](../THEORY.md#640-one-message-about-the-value-of-more-reading) · [Check](../REPRODUCE.md#go-verify-fixed-length-messages-and-transmission-errors)

## What changes when the message must fit one question?

Consider three possible instructions. The sender can ask the reader to keep the cheap answer, check one candidate, or look deeper. Which three actions those instructions represent can depend on the visible rank and quotation length. The receiver can also use a random draw shared with the sender. The five actual actions always return a recorded response after zero, one, two, four or eight complete reads. The sender may select a different instruction per request. It cannot queue messages about other questions.

The optimization keeps answer F1 and correct source within one point of eight reads overall. It also keeps F1 within one point on 1,244 late sources and on 480 hard ones. All constraints are on averages. Within each observation group the sender and receiver may choose among codebooks by drawing the same random number before the message.

| Visible at the receiver | No instruction | Two symbols | Three | Four | Five |
|---|---:|---:|---:|---:|---:|
| Neither property | 7.800 | 1.497 | 0.383 | 0.348 | 0.330 |
| Returned passage rank | 7.587 | 1.054 | 0.378 | 0.346 | 0.330 |
| Rank and quote length class | 7.290 | **0.938** | **0.372** | **0.342** | **0.330** |

These are minima over **all** shared codes with the stated alphabet. A single binary message without the length class misses the one-passage target even if the answer to the binary question is always correct. Given both properties, that same target becomes possible. The difference between three and five symbols is only 0.043 reads. The [smallest sufficient alphabets](../results/signal_minimum.csv) were checked at every original budget.

## How robust is one instruction?

Flip a binary answer at random, independently for each request. For four messages, replace the intended message by a uniformly chosen *different* one with the same stated probability. Allow the sender and receiver to redesign their code for each error rate. The table gives the largest verified feasible error and the smallest verified impossible error for each protected budget. Both visible properties are provided. The last column gives the error at which the earlier information lower bound first rules the budget out, to the nearest tested tenth of a percentage point on the grid.

| Symbols | Full reads allowed | Feasible error | Impossible error | Excluded by capacity alone |
|---:|---:|---:|---:|---:|
| 2 | 0.50 | None | 0% | 13.1% |
| 2 | 0.90 | None | 0% | 27.6% |
| 2 | 1.00 | **0.8%** | **0.9%** | 30.4% |
| 4 | 0.50 | 5.3% | 5.4% | 37.9% |
| 4 | 0.90 | 15.1% | 15.2% | 53.9% |
| 4 | 1.00 | **16.7%** | **16.8%** | 56.7% |

A four-symbol message can be sent in two bits. In this experiment we corrupt the **whole symbol**. At a one-read budget the result survives an error rate at least 18 times the smallest one that breaks the binary case. With a binary message, even a channel that can convey far more mutual information than the minimum of 0.1148 bits can fail. The way errors are distributed among the possible instructions matters.

A confusion matrix from a real predictor is a different object. For example, every error could fall on those cases in which the source came late. These bounds cannot be used to set a classification accuracy target without checking who is affected. Nor does an error rate of 0.8% mean the returned answer is correct on 99.2% of questions.

## What does the ideal code do?

- Two symbols let it keep the cheap answer 30.98% of the time and buy one passage on 62.12% of requests. It pays for all eight on 2.91%. The two symbols can describe more than two actions overall because each visible group can have a different decoder.
- With three symbols it keeps the cheap answer **71.61%** of the time. It buys just one on **26.16%**, and all eight on **1.03%**. The higher resolution lets it keep more easy answers while still directing extra work to rare failures.
- In the optimum with two symbols, only one of 32 visible groups mixes different decoders. Fixing every group to the code with the largest individual probability makes the four limits **infeasible** for that assignment. For three symbols the same shortcut gives 0.372262 full reads, just 0.000034 above the best shared strategy. This provides a feasible fixed decoder. Its sender still knows every outcome.

Across [57 fixed assignments](../results/signal_fixed.csv), 23 could not meet the four requirements. A separating price vector proves impossibility for each of those assignments. In those rows the eight-read fallback is charged as an alternative to the failed assignment. It says nothing about the best *other* fixed assignment.

## What this establishes

The [verifier](../src/signal_verify.py) proved 57 exact optima. It checks every possible subset of decoded actions, including codes with repeated symbols, using the [compact witnesses](../output/signal-laws.json.gz). For each price, the sender can choose the best intended symbol row by row. Subtracting the priced loss allowances from this lower bound gives exactly the expected cost of the published mixture. The [search record](../results/signal_fit.csv) describes how many columns entered each restricted optimization.

The **practical candidate** is a question-specific choice among at least three useful actions. One extra level could express which later passage is likely to rescue a wrong first quote. The encoder has to learn this from evidence actually available before the next read. None of these retrospective optima is a measured latency saving or an estimate of test accuracy on unseen texts.
