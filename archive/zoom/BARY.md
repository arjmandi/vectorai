# Can we fit an attention field without inventing extreme values?

[Earlier numerical discrepancy](evidence/MATCH-DRIFT.md) · [Local reference implementation](MATCH.md) · [Treatment of new words](SEAM.md)

## The obstacle

The fitted value in one head reached 76,288 in magnitude. In that head the largest original coordinate was 24.25. An ordinary regression can approximate the calibration vectors through cancellations that require much finer arithmetic and more data than are available to a new question. The observation motivates an intervention. It does not by itself establish the cause of the earlier changes.

We want a compact attention memory whose values stay in the coordinate ranges of the original story. The full model supplies example queries before any real question arrives. Make a prediction about an observable quantity, the amount of an attention response that has to survive if new words compete with it.

## Put the mass and message together

At every internal query, divide the exponential weights by their sum over the story interior. Keep the probabilities of the retained words **without renormalizing**. These columns form a matrix $P$ with retained row sums $\rho$. Let $T$ contain a leading one and the original response $Y$ in every row. Each retained word initially carries one unit of mass and its original message. The coefficient matrix $X$ will store a mass and a **mass times message** per retained entry. A future query uses the log of the mass as a bias and the message recovered by division as its value. No training examples or omitted keys are required at service.

Place the origin and scale for each channel at the midpoint and half width of that story head's observed range. In these coordinates the new coefficient for a retained entry is the sum of its original coefficient and an added bundle $(a,z)$, where $a\ge 0$ and each $|z_j|\le a$. Each added unit therefore carries a message in range. A zero-width channel remains constant. Keep the original boundaries and position conventions.

Fit by an explicit step of a gradient flow for $\|T-PX\|^2$ in specified row and column metrics. In the first step, each probe sends the contribution of the omitted words to its retained neighbors in proportion to their conditional attention. This step gives a convex combination of actual story values and conserves a weighted sum of both moments. Further steps can restore finer structure. Constrain them to the permitted range. We will also add the derivative of both moments along a rotary displacement and test whether it buys anything over a direct fit.

## What this builds on

- [Attention Matching](https://arxiv.org/abs/2602.16284) already matches mass and output on calibration probes. [WeightedKV](https://jhc.sjtu.edu.cn/~bjiang/papers/Yuan_ICASSP2025_WeightedKV.pdf) uses attention weights for convex value merging. [ResKV](https://arxiv.org/abs/2607.29591) adds a separate residual memory for omitted contributions. Here the omitted numerator and denominator move to the retained support and no extra entry is needed.
- [Expected Attention](https://arxiv.org/abs/2510.00636) estimates future attention for selection. [AfterMath](https://arxiv.org/abs/2601.21686) highlights the importance of errors after the layer has completed. We keep the selection fixed when comparing fitted coefficients and check the eventual model decision.
- For nonnegative matrices, row and column normalization of a gradient update is a classical idea in [simultaneous algebraic reconstruction](https://link.springer.com/article/10.1007/s11075-025-02163-0). Our tests concern the conserved statistics, the bound for new words and the constrained extension of that update. A gradient interpretation alone does not establish a computational benefit.

## Tests before a deployment claim

First check the identities, the range condition, degenerate probes, a projection against independent enumeration, and a counterexample to the claim that a lower probe loss guarantees a better answer. Compare the numerical field update with an explicit direct weighted redistribution. Use identical input arrays for matched methods. Check single-precision batched calculations against a separate double-precision implementation. Publish aggregate numerical errors.

Next run a separately specified training-only pilot. Keep source position selection, budget, calibration and answer model fixed within each contrast. Include raw selection, simple rescaling, regularization of values alone, the published reference variant and the earlier relative and angular fits. Test alternative physical orders and charge all stages. Do not select a grouping by its accuracy. A later development comparison must remain separate from any story used to fit, tune or diagnose this method. A local error reduction, a bound on value magnitude or exact aggregate conservation is insufficient evidence of better semantic recall.
