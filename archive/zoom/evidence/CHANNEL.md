# How much more must we know to decide when to read?

**At one full passage per question on average, the missing signal needs at least 0.114803 bits per request beyond the suggested passage's rank and the quotation's length class.** An ideal encoder that knows all five outcomes can achieve this within 0.000001 bits. Finding the right signal cheaply is the open problem. A real predictor can transmit many bits and still ignore the fact that would change the answer.

[Plan](../CHANNEL.md) · [Action checks](../results/channel_audit.csv) · [Minimum reads](../results/channel_exact.csv) · [Minimum information](../results/channel_rates.csv) · [Proof](../THEORY.md#635-what-extra-information-must-a-routing-signal-provide) · [Verify](../REPRODUCE.md#gn-verify-five-actions-and-their-information-requirements)

## Why the first decision matters

A search returns eight candidates. A cheap locator suggests one passage and an exact quotation. Before paying to inspect any full passages, choose whether to return the quotation or read the first **1, 2, 4 or 8** passages in the original retrieval order. Those five choices have very different consequences. On the first 10,000 questions alone, the locator's quote scored 63.39 F1 and picked the right passage 87.61% of the time. Reading the first passage instead raised F1 to 76.57 and reduced correct sourcing to 80.96%. Doing more can lose the correct source.

Use the three [recorded panels](RECOVERY.md), totaling 30,000 questions and 150,000 scored answers. Hold four means within one percentage point of the eight-read service. Score word-overlap F1 and the right source overall. Also protect F1 on 1,244 questions where retrieval put the true source fourth to eighth, and on 480 where the locator's order put it there. The latter ordering comes from the original service. Its first place differed from the passage returned by the locator alone on 215 requests. We used the **returned** rank in the retrieval list for the visible signal. No subgroup label is supplied to that interface.

## How few full passages could a policy read?

We gave each group a separate lottery over the five choices and optimized it with advance knowledge of all grades. The primary condition is the middle column. Every entry is the expected number of full reads per question at an exact optimum, rounded here.

| Information available to select the lottery | Two overall limits | All four limits | All four, no loss |
|---|---:|---:|---:|
| Same for everyone | 4.491 | 7.800 | 8.000 |
| Returned passage rank | 2.385 | 7.587 | 8.000 |
| Rank and quote length class | 2.341 | **7.290** | 8.000 |
| Identity of the service block, in hindsight | 3.852 | 6.155 | 7.105 |
| All individual outcomes, in hindsight | 0.297 | **0.330** | 0.361 |

**Rare errors change the answer.** With only the two overall limits, the unrestricted oracle needs 0.297 reads but loses 25.89 and 27.21 F1 points on the two small groups. It can meet the subgroup requirements for an extra 0.033 reads. The policy with just rank and length needs an extra 4.949. The issue is concentrating work where it matters.

With all four limits, the unrestricted oracle uses only the cheap quotation on 74.41% of requests. It reads one passage on 22.32%, two on 2.14%, four on 0.66% and eight on 0.47%. These are expected frequencies. It is allowed to offset some mistakes by outperforming the full reader elsewhere. It cannot be put into service because it sees every grade.

## How much information would close the gap?

Give a new predictor the ability to send a signal about each request. Evaluate how strongly its chosen action depends on the individual question after accounting for the visible information. The unit is conditional mutual information in bits. A private random choice independent of the question contributes zero. A fully deterministic choice balanced between two actions within each group contributes one bit. This is a way to ask how selective a good policy has to be.

| Mean allowance of full reads | No visible information | Given rank | Given rank and length |
|---:|---:|---:|---:|
| 0.50 | 0.51433 | 0.46841 | 0.44207 |
| 0.75 | 0.32621 | 0.24223 | 0.22354 |
| **0.90** | **0.26860** | **0.16340** | **0.15047** |
| 1.00 | 0.24012 | 0.12379 | 0.11480 |
| 1.25 | 0.18759 | 0.06194 | 0.05991 |
| 1.50 | 0.15046 | 0.04036 | 0.03872 |
| 2.00 | 0.10074 | 0.02418 | 0.02280 |
| 4.00 | 0.02764 | 0.00724 | 0.00638 |

The entries are rounded lower endpoints. At 0.90 reads with both visible features, the interval is **[0.150472694894, 0.150472708080]**. One feasible policy achieving the upper endpoint uses the quotation alone on 25.52% of requests, reads one on 67.61%, two on 4.23%, four on 1.79% and eight on 0.84%. At a higher work allowance it can afford more independent randomness. The lowest-rate policy and the fewest-reads policy answer different questions.

## What was proved?

- The [histogram](../output/channel-optimum.json.gz) has 3,724 anonymous types, plus separate totals for 237 service blocks. Aggregating identical loss vectors with the same free signal leaves 2,575 to 3,668 types without changing the optimization. The [first search](../results/channel_floor.csv) had two residual gaps below $5\times10^{-19}$ reads. After [exact pivots](../results/channel_pivots.csv), independent rational checks proved all fifteen optima.
- For each budget and observation, the [optimization](../results/channel_fit.csv) proposed a price for each constraint and one trial lottery per group. A [standard-library program](../src/channel_rates.py) used those integers to compute a lower bound and build a feasible upper witness. The largest common repair fraction was below 0.00000136. No constraint was exceeded after repair. The largest gap across 24 intervals was **0.000000633651 bits**. The predeclared target was 0.0001. [The small certificate](../output/channel-rates.json.gz) contains neither a language model nor any individual text.
- The guarantee concerns a uniform draw from this finite list and a stochastic policy. A small average number of bits does **not** show that one deterministic yes/no message works on each request. It says nothing about recovering a book, preserving quotations with no source or predicting the signal on a new collection. Giving the controller every distinct question identity would make its conditional information requirement zero on this list.
- Timing still includes the cost to search, locate and predict, unequal passage lengths and batching. A budget of 0.9 full reads is a scientific target. It is not a measured twofold saving. The [block-level time limit](UNION.md) covers a different set of actions and charges elapsed seconds.

**Implication for Vectorai.** Treat a field value as a forecast of the benefit of a specific next observation. For each question, test whether the signal distinguishes a cheap adequate answer from one needing a later source. Report what it cost to produce the signal and how often that decision failed on the two difficult groups. Numerical fidelity only matters to this objective when it changes the forecast usefully.
