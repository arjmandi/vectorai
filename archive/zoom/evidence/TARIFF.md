# Can review scheduling alone ever double the saving?

**No, for the current three-review contract on these 1,953 requests.** Even allowing a scheduler to choose dates in hindsight on each actual response, no safe policy can improve on a simple deployable rule by more than **1.127×**. This holds simultaneously for every nonnegative price of a displayed word, including zero, under the specified stopping probabilities. It also holds with any common nonnegative preparation cost.

There is a useful advance inside that limit. The new planner picks when to spend a model call and when to display an extra paragraph. It solves every word price in one pass. At equal unit prices its avoidable bill was 613,418 versus 688,621 for optimized fixed dates and 716,218 for a simple adaptive rule. Most of the final context is already required. Including those words leaves a **1.014×** ratio against the optimized fixed schedule.

[Study plan](../TARIFF.md) · [Relaxed constraint](../TARIFF-LIMIT.md) · [Proofs §§506–509](../THEORY.md#506-how-to-price-extra-context-at-every-exchange-rate) · [Reproduction](../REPRODUCE.md#el-price-review-and-extra-words-together) · [Previous review-only study](CARRY.md)

## 1. What we held fixed

Three binary decisions from an existing second reader choose one of eight possible continuations of a book search. For each of 1,953 questions the reference display consists of 8, 16 and 32 nested paragraphs. A cheaper policy can leave some of the decisions unread, provided it **always** keeps the complete reference set and everything previously shown. The displays may hold up to 9, 18 and 36 paragraphs. Every possible reply must be safe.

We use the same recorded machine scores as [CARRY](CARRY.md), independently for each request. The assumed probabilities of stopping at the first, second and third levels are 1/2, 1/4 and 1/4. The bill is the sum of input tokens for each additional judgment actually requested, plus $\lambda$ times the number of words in the final display. This assumes reuse of earlier content. The price $\lambda$ is a scenario variable. Predictions about session lengths, text cost or model latency have no external calibration here.

## 2. A short proof that does not depend on learning the right probabilities

Take the simple rule that, whenever the next union would be too large, asks for the judgment expected to remove the most paragraphs per token. On these recorded responses it spent **325,282** review tokens and showed **5,259,162.25** final words in expectation.

Each possible path through any other policy chooses one of four dates for each review, including never. We considered all 64 choices per question, using the actual reply to check the smallest possible safe display along that path. The most optimistic scheduler can even choose the dates in hindsight. It would still need **at least 288,634.5 review tokens**. And the reference alone requires **4,868,226.5 words**, even if all judgments were free.

For any nonnegative exchange rate the largest possible improvement factor over the simple rule is bounded by

$$
 \frac{325282+\lambda\,5259162.25}{288634.5+\lambda\,4868226.5}
 \le \max\left(\frac{325282}{288634.5},\frac{5259162.25}{4868226.5}\right)
 = \frac{650564}{577269}\approx 1.127.
$$

The first ratio is a weighted average of the two ratios on the right. Adding a common cost to both pushes it toward one. We need no assumption that one policy achieves both lower limits. **To achieve 2×, change the problem outside this scheduler.** Possible changes include a less expensive representation of the mandatory passages, sharing the reviews across requests that truly match, or revising which facts must be preserved. Each change needs its own evaluation.

A separate [Python implementation](../experiments/tariff_limit.py) used ordinary sets and the actual observations. It checked 124,992 schedules, found 72,424 feasible on their observed paths and independently reproduced the lower bounds, price-one minimum and simple controller's bills. No outputs from the optimized recursion enter this calculation. [Integer certificate](../results/tariff_limit.csv) · [Per edition](../results/tariff_independent.csv)

## 3. What the best modeled decision looks like

With a fixed review policy, cost is a straight line in price. At each step we can either show the union if it fits, or buy any unanswered judgment, branch on its result and continue. We combine the two child curves at their exact changes of slope and keep only the cheapest lines. The result gives every nonnegative price, including narrow intervals missed by a grid. We separately solve the best fixed choice of dates for each question.

We used the fitted eight-state probabilities from [ROOTED](ROOTED.md), rounded to positive integer counts totaling 65,536. The maximum measured change in total variation was 0.000111 or less. The [native scheduler](../native/tariff.cpp) kept 15,708 adaptive and 8,478 fixed prescriptions across the workload. At most 15 were needed per request for the adaptive curve. Every one of their 193,488 possible response paths was checked against the hard requirements. The [independent audit](../src/tariff.py) reproduced both coefficients of every retained line with integers. Solving both curves took 0.155 seconds in total on one CPU thread with cached inputs. Verification added 0.551 seconds. A separate local model job was running. These figures exclude creating the eight menus and executing any additional reviews. [Inventory](../results/tariff_routes.csv)

For an exchange rate of one, increasing the number of purchased review tokens from 307,710 to 428,861 saved 231,186 extra displayed words versus the earlier review-only rule. Rounding the state probabilities and preferring fewer words on ties can change the selected prescription even at price zero.

| Policy at unit prices | Reviews | Extra words | Avoidable cost | Total including required words |
|---|---:|---:|---:|---:|
| All judgments now | 1,205,321 | 0 | 1,205,321 | 6,073,548 |
| No extras, adaptive | 876,957 | 0 | 876,957 | 5,745,183 |
| Adaptive ignoring words | 307,710 | 415,743 | 723,453 | 5,591,679 |
| Immediate reduction per token | 325,282 | 390,936 | 716,218 | 5,584,444 |
| Fixed dates pricing both | 505,779 | 182,842 | 688,621 | 5,556,847 |
| **Adaptive pricing both** | **428,861** | **184,557** | **613,418** | **5,481,644** |
| Hindsight limit, unavailable | 410,244 | 175,006 | 585,250 | 5,453,476 |

Each column is rounded independently. The [underlying bills](../results/tariff_costs.csv) contain fractional amounts because of the stopping assumptions. At equal weight for 19 works, the adaptive price policy saved 38.09 units per question versus fixed dates [32.71, 43.47], 52.77 versus immediate reduction [37.21, 74.20] and 56.96 versus adaptive review-only [39.01, 81.18]. Intervals use 20,000 paired resamples, grouping editions of the same work, with the 5% family budget shared across these three comparisons. [Uncertainty](../results/tariff_paired.csv)

## 4. What changes as the price moves?

| Per-word price | Reviews | Extra words | Full review divided by adaptive total |
|---:|---:|---:|---:|
| 0 | 307,710 | 414,670 | 3.92× |
| 1/8 | 309,050 | 400,745 | 1.87× |
| 1/2 | 340,782 | 304,484 | 1.24× |
| 1 | 428,861 | 184,557 | 1.11× |
| 2 | 579,124 | 82,179 | 1.04× |
| 8 | 845,165 | 2,967 | 1.01× |

At higher prices the forecast of extra words cannot increase. On the observed assignments it increased at **104 of 13,755** adaptive switches, affecting 91 requests. The maximum increase was 392 expected words. A policy switch can tie on predicted cost while changing what happened on one particular reply. [Switches](../results/tariff_switches.csv)

We checked the two sides of every one of 24,753 distinct switch prices, plus four additional changes of the cheapest competitor inside those intervals. The largest observed factor over the cheapest equally safe alternative at each price was **1.01613×**, near a price of 0.868. This is a retrospective comparison to the best competing aggregate bill. Even the separate hindsight lower bound leaves a maximum further factor of 1.06609× over the new planner. [Extrema](../results/tariff_extremes.csv) · [Sweep](../src/tariff_scan.py)

The robust result applies to this workload, reply definition, prices, allowed displays and repeated use of the same benchmark. The costs exclude model dispatch, batching, computation of the common menus and the quality of generated answers. A model that initially chose better evidence would be solving a different and more useful problem.
