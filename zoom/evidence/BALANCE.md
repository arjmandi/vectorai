# Can we change relationships while preserving the importance of each passage?

A fact may matter for several explanations. A reader that updates its estimate of which facts belong together can inadvertently demote a fact it already scored well. The experiment asks if those two predictions can be separated. **Yes for probability modeling.** It also shows why the distinction is important. A more accurate probability distribution need not improve the eight paragraphs a reader sees.

## 1. A question with several possible explanations

Let a possible explanation be a set of addresses. Keep uncertainty about the total number needed, the number represented in the 512 candidates and the common topic that connects them. Within a component with $h$ represented sources, give each $h$-element subset probability proportional to the product of its positive passage weights. A dynamic program normalizes that entire distribution. One reverse pass computes the marginal probabilities of inclusion. An address's expected share of the explanation divides its contribution by the hypothesized total count, including unobserved evidence. The expected shares can sum to less than one.

The components disagree about which addresses belong together. Keep their masses fixed. Multiply address $i$ by the same $\exp(x_i)$ across all components, renormalizing each separately. Move the aggregate expected shares $s(x)$ to a trusted target $s^*$, supplied here by a single-component model with the same count forecast. Different components can still express different associations.

$$
\dot x_i = \log s_i^* - \log s_i(x).
$$

[Sections 111 and 112](../THEORY.md#111-a-flow-that-preserves-marginal-evidence-and-permits-different-relations) prove existence and uniqueness up to a common offset for this compatible positive target. The fitted law minimizes a weighted relative entropy subject to those aggregate shares. The flow decreases a convex potential whose gradient is the share residual. An undamped full step is safe under the stated assumptions. The implementation uses safeguarded combinations of recent residuals to accelerate convergence. No field image is sampled.

### A bound on what remains unknown

Let $g=s^*-s(x)$, sort it in descending order and sum all proper prefix sums to obtain $B(g)$. This equals half the sum of absolute differences over all unordered coordinate pairs. In a fixed-size product law, distinct address indicators have nonpositive covariance. Counts in nested address sets consequently have nonnegative covariance. Integrating along the unknown route to the optimum bounds the weighted total variation by $B(g)$. Sorting the *observed* residual eliminates the need to know that route.

For at most four sources, with the linear share term held at the known target throughout, a chosen display has at most **search gap + $8B(g)$** regret in limiting predicted reward. The bound is simultaneous over all candidate displays. It requires the model assumptions and real arithmetic. It does not bound the probability of a mistake about the book. Code uses floating-point arithmetic and cross-checks against tighter solves and exhaustive small cases.

[Proof](../THEORY.md#113-from-an-unresolved-share-to-a-bound-on-every-possible-display) · [Plan](../BALANCE.md) · [Numerical controls](../BALANCE-EVAL.md) · [Projection](../src/balance.py) · [Small cases](../tests/test_balance.py)

## 2. Which probabilities improved?

Use only uniquely mapped targets for the probability scores. This leaves 1,858 requests on the primary 19 titles. Inclusion scores evaluate the forecasts before observing the counts. The set log loss conditions on the observed total and locally represented counts, which isolates whether the reader assigns mass to the right combination at a given size. Actual display selection never gets those counts. The table uses the [two-reviewer fragment reader](FRAGMENTS.md). Lower is better in every column.

| Joint law | Conditional set log loss, nats | Summed squared membership error | Summed squared share error |
|---|---:|---:|---:|
| Single component | 5.95279 | 1.30892 | 0.21359 |
| Topic mixture | 5.92024 | 1.32464 | 0.21637 |
| **Share-preserving mixture** | **5.88440** | **1.30909** | **0.21359** |

The adjusted law reduces conditional set log loss against the single law by 0.0684 nats [0.0355, 0.0991]. Reductions are 0.0771 [0.0430, 0.1099] and 0.0819 [0.0470, 0.1166] on the two unreviewed designs. Against the unconstrained mixture the two-reviewer conditional gain of 0.0358 [-0.0036, 0.0769] is inconclusive. The membership error improves by 0.01555 [0.01172, 0.01955] compared with that mixture and stays close to the single component. Matching share error to the single law follows from the construction. It is a consistency check.

[Conditional scores by book](../results/balance_test_calibration.csv) · [Additional paired intervals](../results/balance_calibration_diff.csv)

## 3. What did readers actually see?

The search maximizes the probability of completing the required set by eight paragraphs, plus half the mean expected coverage at one, three, five and eight. Among a fixed final set, sorting by share maximizes the second term. If one passage dominates another across components and in share, an optimum exists that includes the superior one first in the membership decision. A canonical tie order prevents cyclic pruning. Comparing an incumbent with admissible bounds on unseen continuations avoids enumerating all eight-element subsets.

The [search clock](../results/completion_clock_test.csv) on the original mixture took 0.148 s for 1,953 requests. The exact search expanded 25.84 nodes on average and at most 2,199. Local swaps reached the same measured decisions in 0.119 s without a guarantee. A 128-node cap also matched the decisions, but failed to certify 37. The linear approximation changed 468. These are selection costs with probabilities already computed.

| Reader | Complete at eight | Mean coverage across four depths |
|---|---:|---:|
| Direct fragment ranking | 41.03% | 59.36% |
| Original mixture | 40.56% | 59.07% |
| Adjusted mixture, local swaps | 40.78% | 59.32% |
| Adjusted mixture, certified search | 40.78% | 59.32% |

On the 1,861-request display panel the adjusted law gained 0.25 coverage points [0.05, 0.45] over the original mixture. Against direct ranking, the changes are -0.25 points [-0.62, 0.13] for completion and -0.04 [-0.08, 0.01] for coverage. A better probability model does not yet justify replacing direct ranking for this particular fixed display.

[Set model](../THEORY.md#108-a-normalized-mixture-over-possible-explanations) · [Search proof](../THEORY.md#109-exact-search-over-a-nested-display-with-a-bound-when-interrupted) · [Quality](../results/balance_test.csv) · [Differences](../results/balance_test_diff.csv)

## 4. How much work buys the same numerical guarantee?

With a $10^{-5}$ projection regret allowance, adaptive history met the target on **5,859 of 5,859** requests across three designs, including cases outside the quality panel. There were no recorded search gaps. The two-reviewer model used 11.12 iterations on average and at most 35. Fixed 22, chosen on development books, missed six. Plain full steps missed 402 and quarter steps missed 824 by the original cap of 1,024 iterations. All of these misses are retained in the [original clock](../results/balance_clock_test.csv).

The [repair trial](../BALANCE-REPAIR.md) carries each unfinished state into an accelerated recovery and charges that work. Fixed 35 and the symmetric method's 22 are hindsight controls, informed by the first trial. The controls below all achieved the projection tolerance and agreed on the eight-element sets with a tighter solve. Ratios divide the alternative time by adaptive time. Intervals use paired resampling by title, grouping the overlapping pair.

| Solver over 1,953 requests | Initial misses | Seconds including recovery | Solver ratio | Ratio including posterior construction |
|---|---:|---:|---:|---:|
| Quarter steps | 824 | 31.463 | 39.50× | 27.49× |
| Unit steps | 402 | 19.103 | 23.98× | 16.81× |
| Same accelerated method, fixed 35 | 0 | 2.339 | 2.94× [2.83, 3.05] | 2.34× |
| Symmetric method, fixed 22 | 0 | 1.582 | 1.99× [1.92, 2.06] | 1.68× |
| Development choice, fixed 22 | 6 | 1.495 | 1.88× [1.81, 1.94] | 1.60× |
| Check only at powers of two | 0 | 1.095 | 1.37× [1.36, 1.39] | 1.26× |
| Fixed 12 then recover | 570 | 0.998 | 1.25× [1.24, 1.26] | 1.17× |
| Symmetric adaptive history | 0 | 0.939 | 1.18× [1.15, 1.21] | 1.12× |
| **Adaptive history** | **0** | **0.796** | **1.00×** | **1.00×** |

If the only goal is to repeat the final display on this sample, the conclusion is weaker. Before recovery, 12 steps already gave identical sets with 570 failed bounds, eight steps differed once, four steps differed four times and zero steps differed 1,282 times. Even a looser adaptive tolerance of 0.01 happened to match every set. This leaves room for a more targeted decision certificate. None of these clocks includes retrieval, neural scoring, training or preparation of the book.

[All designs and gaps](../results/balance_test_work.csv) · [Rerun and recovery](../results/balance_repair.csv) · [Inference at a word limit](BIDS.md) · [Reproduction, Q](../REPRODUCE.md)
