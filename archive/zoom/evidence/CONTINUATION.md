# Does the next read unlock a later answer?

**Sometimes. We know how to value this exactly given a history tree. Learning that value from the available examples lost to simpler policies on the two large transfer tests.** This is a distinction between the decision problem and predicting its inputs.

[Original question](../CONTINUATION.md) · [Training rules](../CONTINUATION-FIT.md) · [Choices](../output/continuation.json) · [Proofs](../THEORY.md#209-what-is-the-value-of-continuing-one-question) · [Rebuild](../REPRODUCE.md#bl-learning-the-value-of-continuing)

## One decision at many prices

Fix an order for opening the eight candidate answers. A history is what has actually been observed after any prefix. Credit arrives exactly once, at the last purchase needed to include the full reference choice. We can assign that event when training from a completed record. The running service cannot observe it.

Let $w_i$ be the mass reaching state $i$, and $b_i$ the mass receiving credit on the next action. For cost $x$ per inspection the net benefit of continuing is
$$
G_i(x) = b_i - x w_i + \sum_{j\text{ child of }i}\max(0,G_j(x)).
$$
The contribution of a later branch can make an apparently useless next step worthwhile. The decision changes at a single price. Each branch also needs every ancestor purchased. Intersecting those requirements gives one decreasing price along a trajectory. This calculation is related to [index policies](https://arxiv.org/abs/1902.07856) and [order-restricted regression](https://arxiv.org/abs/1904.04761). For example, two indistinguishable histories with the same probability of needing the next or the subsequent action give prices ½ and ½. Teaching from the already revealed best path can instead give ¾ and ¼.

We [derived a differential equation](../THEORY.md#212-a-price-differential-equation-and-a-resolution-guarantee) as the price declines. Its slope accumulates work on active branches. A forward grid of width $\delta$ brackets each crossing within tree height times $\delta$. An exact merge processes the changes without using a grid. On the [253-state example](../results/continuation_grid.csv) there were 64 prices. A single step changed 196 state decisions. At 4,096 steps three still differed. The bracket never certified a wrong choice. The exact merge gave the same decisions as solving the tree separately at each price. The respective times were about 0.26 and 16.54 milliseconds in that diagnostic. Numerical resolution and generalization differ.

## What transferred

Training used 12,933 completed trajectories from the earlier four training sources. The temporal features described remaining candidates, the current winner, observed replies and the nominated next candidate. Choices were fixed using three held-out development collections in turn. The two large sets below were not used to select these rules. Their [survey](WITNESS.md) covers at most 1% residual mistakes with 95% confidence per fixed deployment. Expected calls include all survey corrections. Eight is exhaustive. Lower is better.

| Reproduce the one winner | Earlier order | Empirical tree | Direct network | Boosted average | Learned monotone field |
|---|---:|---:|---:|---:|---:|
| [TriviaQA-web](../results/continuation_scores_TriviaQA-web.csv) | **4.99** | 6.17 | 5.06 | 5.03 | 5.56 |
| [SearchQA](../results/continuation_scores_SearchQA.csv) | **5.48** | 7.05 | 5.67 | 5.57 | 5.82 |

The boosted rule had the lowest cost on development. The end-to-end network uses a running minimum and log loss. The direct network simply estimates whether anything remains missing. These comparisons use the same local order. In 5,000 common random assignments, the end-to-end network beat the earlier formula on only [20.9% of draws](../results/continuation_paired_TriviaQA-web.csv) on TriviaQA-web and [34.3%](../results/continuation_paired_SearchQA.csv) on SearchQA. The chance of winning on one draw and the difference in expected bills answer different questions.

**A second test required the winner throughout the full interval of auxiliary weights.** The selected direct tree ensemble predicted immediate credit. It needed 5.02 and 5.41 calls on the two large tasks, compared with 5.39 and 5.77 for the neural field. The latter used a learned nonincreasing logit along the reading path. For this offer the selected direct and neural forecasts both used cheap local ordering. The choice of order is part of the task.

We also [replayed the policy causally](../experiments/continue_causal.py) to check that each partial decision saw only purchased replies. The outcome is a cost in calls or tokens. The timers are for the controller, excluding live neural passage reading. A continuous resource price is useful for constructing a decision rule with a certificate. Learning the future benefit of a step remains the weak link.
