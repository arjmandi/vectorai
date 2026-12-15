# How much could better decisions save on each question?

**The last 300 matches cost 299,855 verifier tokens.** With the answer key and every recorded result in hand, we could reproduce 99% of the original 30,000 answers for 72.75 input tokens per request on average. Reproducing every one requires **82.74**. Preserving each question's grade instead of its exact quotation would cost **51.41**. Finding the right requests in advance is the scientific problem.

[Plan](../INVOICE.md) · [Proofs](../THEORY.md#362-the-exact-cost-of-protecting-each-question) · [Pointwise minima](../results/invoice_exact.csv) · [Matching curve](../results/invoice_curve.csv) · [Aggregate limits](../results/invoice_limits.csv) · [Certificates](../output/individual-readers.json.gz)

## The answer you promise changes the price

Each of the 30,000 questions in three collections has 33 outcomes from [the timed experiment](RECOVERY.md#live-requests-on-three-additional-collections). We kept the actual bill attached to each reply. A verifier charge of zero means the inexpensive locator could supply the text. The search, index and locator still cost time. The table gives separate minima for each type of bill. Each minimum can require a different selection.

| Obligation on every request | Mean charged tokens | Mean calls | Requests that could skip all calls |
|---|---:|---:|---:|
| Same source and exact boundaries as eight checks | 82.74 | 0.650 | 14,809 |
| Same source only | 38.26 | 0.251 | 26,729 |
| No lower answer F1 and no loss of source accuracy | 51.41 | 0.432 | 18,907 |

**Averaging hides a real trade.** Requiring zero loss in four averages, including two difficult groups, costs only 32.70 tokens with hindsight. Preserving both grades for each question covers every subgroup, including ones we did not think of. It requires another 18.71 tokens per question. Matching an earlier mistake exactly can cost more still. Human answer credit, locating a paragraph and fidelity to another model measure different things.

| Exact matches requested | Minimum total tokens | Mean tokens | Requests with a positive charge | Price of the final required match |
|---|---:|---:|---:|---:|
| 90% | 1,282,683 | 42.76 | 12,191 | 177 |
| 95% | 1,628,489 | 54.28 | 13,691 | 300 |
| 99% | 2,182,435 | 72.75 | 14,891 | 748 |
| 100% | 2,482,290 | 82.74 | 15,191 | 1,913 |

Take the cheapest bill for matching the full reader for each question. Buy identical answers in increasing order of that bill. Since the list includes a zero-charge proposal for every request, nothing cheaper meets the same count. The first paid match cost 41 tokens. The last 1% required about a thousand apiece. On the separate original 10,000 questions the minimum for all matches was **92.63** tokens, and preserving each question's grades required **41.78**.

## How much information does a useful decision require?

The next calculation permits fractional choices with perfect knowledge of each group's outcomes, with the same probabilities for every member of that group. Group a request by where its cheap locator's favorite was in the original retrieval list, or by the retrieval ranks of the locator's first two or three. For example, a group might prefer the third retrieved source, then the first, then the second. These patterns contain no answers. Use an arbitrary partition with the same group sizes as a control.

| How specific is the choice? | Groups | Minimum tokens, four measures within a point | Minimum calls at that tolerance | Minimum tokens, no loss in any of four averages |
|---|---:|---:|---:|---:|
| One mix for every request | 1 | 273.95 | 1.746 | 1,471.19 |
| First rank | 8 | 252.34 | 1.651 | 324.78 |
| First two | 56 | 213.82 | 1.350 | 276.12 |
| First three | 289 | **160.74** | **1.094** | **200.47** |
| Shuffled groups of those sizes | 289 | 199.39 | 1.367 | 242.28 |
| Choose individually | 30,000 | **30.09** | **0.269** | **32.70** |

The four outcomes are answer F1, correct source, and F1 when the correct source ranks fourth through eighth in retrieval or in the locator's ordering. Protecting only the first two gives 138.01 tokens with three ranks and 29.02 with individual decisions. Even perfectly fitted probabilities on the three-rank partition cannot achieve 128 tokens on this menu while maintaining the four measures. The shuffled partition also beats the single mixture. Hindsight alone is valuable. A single shuffle offers a diagnostic and cannot establish a predictive effect.

## Why this differs from the earlier time limit

The [earlier bound](FRONTIER.md) concerns switching whole readers at boundaries of recorded 128-question blocks. Here a chooser can combine individual replies from within those blocks. Some readers shared a budget among the questions they actually saw. A new combination could change which calls they make, how they batch, what they cost and which answers they produce. These limits characterize the recorded replies and charges. **No conversion from these token figures to seconds or a measured speedup is justified.**

The [independent checker](../src/invoice.py) verified exact lower bounds and feasible witnesses in **all 96** aggregate problems, as well as the separate pointwise costs. Nine problems needed further exact arithmetic to settle ties after an initial numerical solve. The checker verifies the mathematics on anonymous numerical data. The [live grading path](../experiments/recovery_times.py) binds the costs and outcomes to their source records.

```sh
python3 -S -m src.invoice output/individual-readers.json.gz
```
