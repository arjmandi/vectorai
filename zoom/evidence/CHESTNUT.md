# How much should we listen to a word we did not reread?

[Question and assumptions](../CHESTNUT.md) · [Sharp bound](../THEORY.md#902-the-exact-cost-of-trusting-stale-context) · [One-step response](../THEORY.md#905-why-a-larger-value-error-can-call-for-more-stored-context) · [All cases](../results/chestnut_laws.csv) · [Resolution](../results/chestnut_steps.csv)

A stored passage has its own estimate of what every word means. The reader can keep that estimate as context while spending its new computation elsewhere. Its best weight depends on the objective. For a **fixed incoming attention query**, we can now compute the smallest possible worst error when given just the stored share of attention, a range for each key's change and a bound on how far its value could move.

Suppose the stored and live keys originally get half the weight each. Each unnormalized stored score may be multiplied by anything from a quarter to four. Measure errors in units of the largest allowed distance between two observed values.

| Permitted movement of one stored value | Weight minimizing worst error | Worst error at weight 0.5 | Best worst error |
|---:|---:|---:|---:|
| 0 | 0.55556 | 0.39006 | 0.36296 |
| 0.1 | 0.57714 | 0.45901 | 0.41969 |
| 0.5 | 0.63651 | 0.74451 | 0.66316 |
| 1 | 0.68201 | 1.11779 | 0.99114 |
| 2 | 0.73580 | 1.90000 | 1.69447 |
| 8 | 0.80000 | 6.70000 | 6.40000 |

Why would we give uncertain stored values more influence? The target here is the answer the **true joint reader** would have produced. A large movement can matter most when the true share is high. Ignoring the stored group still leaves us exposed to that error. For this particular worst-case objective we prove the weight increases or stays fixed as value uncertainty increases, all other assumptions held constant. In the example it reaches 0.8 once the allowed movement reaches five diameters. An estimator minimizing typical error under a measured error distribution might do something quite different.

## Numerical check

The calculation used 96 fixed controls and 1,200 seeded cases. Each generated case has a stored share sampled uniformly from 0.0001 to 0.9999. The log multiplier interval has center uniform on [−2, 2] and half-width uniform on [0.02, 3]. Each of the six value limits in the table has 200 cases. For the discrete comparison there are two to eight cached sites. We drew a uniform Dirichlet proportion vector and assigned it 2,048 units by a multinomial draw after reserving one per site. This is a stress test chosen to span regimes. We did not fit those ranges to a real model.

| Rule | Mean worst error over the 1,200 cases | Same weights with the actual group indivisible |
|---|---:|---:|
| Give stored words zero weight | 2.11038 | 2.11038 |
| Use both sets of keys unchanged | 1.78841 | 1.78243 |
| Multiply all stored scores by the geometric center | 1.75081 | 1.74459 |
| Solve the worst-case problem from the total share | 1.65139 | 1.64610 |

The right column measures the same four decisions when only the indicated sites are available. Their optimal weights can differ from the optimum over arbitrary splits. In 881 generated cases the robust weight exceeded the original share. In 319 it fell below it. On the fixed controls using the original share was already optimal 29 times and the geometric center was optimal 24 times, within $10^{-10}$. With a known common score offset the geometric rule is exact. The unweighted averages depend on our design, especially the six widely different value limits.

- For each rule a scalar construction with at most three positions attained the continuous bound. Across the 1,296 cases, an independent bounded optimizer plus root search and the finite formula agreed on the weight within $6\times10^{-15}$. The discrepancy in risk was below $4\times10^{-15}$.
- An [independent enumeration](../experiments/chestnut_check.py) tried 85,540 corner vectors per rule over the two sets. The [subset-sum method](../THEORY.md#904-what-changes-if-the-cached-words-cannot-split) agreed on the maximum to within $4\times10^{-15}$. The gap to the continuous bound could reach 0.65610. The simple curvature bound always held but became too loose to help for some broad intervals.
- With eight uniform intervals the mean excess worst error was 0.00578. With 256 it was 0.000176. Ten successive halvings gave 0.0000804, with a maximum of 0.000409. Solving up to five quadratic pieces removed the approximation. These figures measure the resolution of the **weight**, distinct from the number of source words or available attention positions.
- All [217 core checks](../tests/test_chestnut.py) and [80 sensitivity checks](../tests/test_chestnut_sensitivity.py) passed. The latter check the threshold for saturating at the upper share and the change in weight as value uncertainty rises, including indivisible examples.

## Limit on the claim

This calculation needs a stored share for every live query and head, and credible bounds on score and value changes. Obtaining the former may require a separate reduction or modification of the attention kernel. Establishing the latter without seeing the joint states is a prediction problem. Even a perfect one-layer bound can worsen as the next query changes. These numbers establish the [model of a local decision](../src/chestnut.py) and its [implementation](../results/chestnut_summary.csv). There is no measured end-to-end speedup or human answer improvement here.
