# Can one observation change a whole nested choice?

[Question](CRESS.md) · [Unobserved quantities](CRESS-SOURCE.md) · [Before and after scores](CRESS-FIT.md) · [Why length matters](evidence/THYME.md)

The two scores have been fitted and their masks checked. Their accuracy, the effect of this policy and the tests of conditioning have not yet been inspected. This is exploratory work on the familiar 60 books. The same 220-policy menu as POPPY and THYME has 1,570,691 paths in total. The earlier ceiling involving two additional methods covered a larger menu.

## A decision with one uncertain variable per purchase

At each candidate view $i$ there is an answer score and a supporting-phrase score. Form one scalar with a common nonnegative weight on the phrase score at every scale. Use the same mixture on the prior and after buying that view. Write $a_i$ for the prior and $d_i$ for the difference between the posterior estimate from this reply alone and that prior. The actual human grades remain separate. Use the average of the four forecasts specified in the fitting plan. Admission to a path always depends on literal address containment.

Some candidates have identical model inputs even across widths. Pool nodes to a single physical prompt by a matrix $A$ averaging uniformly over equivalent nodes. Purchasing that prompt reveals all their observed scores and nothing about unread outputs. For planning use a scalar shock per prompt with measurement $y=A d$. At a purchased prompt use each node's own observed score, including any departure from the average change. At unobserved nodes use $a_i$ plus the current predicted shock for its prompt. Record within-prompt discrepancies. A model in which all nodes of one prompt share a shock is an approximation to what buying the prompt reveals. The one-observation value is exact for that model, not necessarily for the observed predictor or for true quality.

Take the mean of the three precomputed similarity matrices, each using either the original entries or their fourth powers. Treat the position-only, vocabulary-only, interval-only and identity alternatives separately. Compute $A K A^\top$, normalize to a correlation on the nonzero diagonal and put one on zero diagonal entries. Retain 85% of this matrix plus 15% identity. The independent alternative uses the identity. Give each physical innovation the same initial standard deviation, fixed by the schedule. The primary kernel is the mean of fourth powers. Higher powers make different views less interchangeable. Test the positive-semidefinite argument, conditioning and differences from independence on pilot and generated inputs. All variances refer to predicted changes in utility, **not** known uncertainties in human scores.

## Continuous conditioning and an exact direct comparator

Let $(m,C)$ describe the current Gaussian law of the unobserved changes. Observing coordinate $j$ with value $y_j$ adds precision $t$ continuously according to
$$
 \dot m=C_{:j}(y_j-m_j),\qquad \dot C=-C_{:j}C_{j:}.
$$
Integrate to infinite precision, using its analytic rank-one update. Compare with direct conditioning of the original covariance on the whole observed subset. The same observations and the same prior determine both. If the decisions agree there is no separate statistical advantage to computing the flow over evaluating its solution.

For the next possible observation $j$, let $b_i=C_{g(i),j}/\sqrt{C_{jj}}$ with $g(i)$ the prompt of node $i$. A purchased node has slope zero. Let $u_i$ be its current utility estimate. Each legal path $p$ has score $\sum_{i\in p} (u_i+b_i Z)$ after a hypothetical purchase, for a single standard normal $Z$. Calculate the expected maximum minus the present maximum and take a maximizing prompt. This is the one-step [knowledge gradient](https://pubsonline.informs.org/doi/10.1287/ijoc.1080.0314) for a constrained family of linear alternatives. It ignores the cost of the later commitment and any need to collect further replies. The final output must pay for those replies.

## How to avoid sorting thousands of paths for every measurement

An oracle for an affine objective at a fixed coordinate chooses the best permitted left and right endpoint for each middle node, then takes the best middle. It can also return the two extreme slopes, breaking each tie by intercept. At an intersection of extreme lines, ask the oracle for a strictly higher alternative. If none exists, the two lines are neighbors on the upper envelope up to redundant ties. Otherwise recur on both new pairs. Compute the normal expectation by summing the slope change times the expected excess of a standard normal over the absolute threshold at each corner. This is a calculation of the full response, with no arbitrary truncation of the state grid. Include a slower verifier that explicitly enumerates all legal paths, sorts and integrates. Exercise degenerate slopes, duplicates, ties, inaccessible nodes and observations shared across levels. Retain disagreements and the actual cost of this computation. No token, data-motion or time savings follow from the mathematical identity alone.

The acquisition schedules, fixed-depth alternatives, thresholds, strongest controls and tests are to be frozen separately before outcome analysis. They must include controls that can see the same measured replies, the length and diversity decisions exposed by THYME, early exits with all final purchases charged, and absolute quality at every width.
