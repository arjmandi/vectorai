# Can we guarantee accuracy for the entire field?

**16 December 2026.** [Observed limitation](evidence/STRIPS.md) · [Reading law](SCATTER-FIT.md) · [New analysis](THEORY.md#475-controlling-all-the-prices-at-once)

Our prior bound controlled the error **at each address** relative to the potential variation of that address. On the symmetric 1,048,576-site problem the error was about $4.37\times10^{-13}$ per address. The total error was $4.59\times10^{-7}$. A price calculation can satisfy an impressive local bound while a reader paying for a whole list still sees an important discrepancy.

We now require a sum of absolute errors at most $\epsilon H$, where $H$ is the highest possible score and the reward is the best retained score. Summing **absolute** errors forbids two large discrepancies from hiding by cancellation. The same guarantee would control the error on every subtotal of sites selected after seeing the approximate prices. Its practical significance depends on how small the totals of interest are.

## Research question

For a fixed tolerance and bounded scores, how many depths are **necessary and sufficient** for a positive integration rule that can be chosen from the list size alone? A depth gives the derivatives for all the sites. It still costs work proportional to the data visited. A different question allows a solver to inspect the data and choose new evaluation locations or use algebra instead.

* Prove an upper bound uniform over laws, including mixtures with very different probabilities of success before and after purchase. Check whether a positive rule can replace many nearly coincident endpoint depths by matching their moments. Keep a separate account of quadrature, omitted score heights and numerical roundoff.
* Prove a matching growth rate in the number of sites for fixed tolerance if possible. Test a family of retention probabilities. A counterexample at a single retention probability could be solved by fitting just one sample to the known answer.
* Include a published numerical comparison. [QuadraSHAP, Proposition 3](https://arxiv.org/html/2605.05870v4#S3) bounds the required Gaussian order from the input factors. Evaluate the stated bound on the same polynomial and tolerance. Also compare to observed error of the Gaussian calculation itself. [Quadrature-TreeSHAP](https://arxiv.org/abs/2605.04497) motivates checking a short fixed rule. These papers address additional models beyond this probability setting. No comparison to their accelerator runtimes follows from the node counts.
* Test the same cases as [before](STRIPS-CLOCK.md), an asymmetric construction, the first requests from 20 book editions and a further range of **analytic** sizes. For any large sizes beyond those actually materialized, keep scalar analytic checks separate from running the whole field. A case where the sum of magnitudes is tiny needs special care, as a bound relative to $H$ can still be uninformative.

This is a numerical research question motivated by a book reader. Its proof cannot establish whether the underlying prices forecast the correct passages or whether any passage improves an answer.
