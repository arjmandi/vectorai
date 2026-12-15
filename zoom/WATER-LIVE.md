# Can we return the same eight passages before finishing the read?

[Derivation of the bound](WATER.md) · [Larger test](SHELVES.md) · [Four original books](evidence/WIDTHS.md)

**15 December.** In an exhaustive simulation on 406 questions the best setting for both kinds of query was normalization by the mean exponential response across **all** source positions, with four high-response types per question term. That diagnostic charged 7.55% of distinct word and paragraph interactions for the contextual questions, 14.07% with type products counted once more. It had the final threshold to hand. Here we will search for it as part of answering a fresh question. We will not use answer keys.

## What counts as an exact answer?

Define the finite inputs and the mathematical score separately. Convert positive normalized IDF weights to multiples of $2^{-40}$ by taking floors and distributing remaining units to the largest remainders in position order. Require all positive and total exactly one. Let $K$ be the resulting **supplied** binary64 matrix of exponentiated type matches divided by each row's mean over source occurrences. Store the correction $A$ including the weighted mean log normalizers, and the nonnegative multiplier $B=\lambda/t$ as binary64. The reference score of passage $g$ with length $n_g$ and type counts $C_{gv}$ is

$$
H_g=A_g+B_g\sum_i w_i\log\left(\sum_v C_{gv}K_{iv}/n_g\right).
$$

For this comparison allow 1 through 256 positive query terms, at most 65,535 positions per passage, $2^{-48}\le K\le 2^{48}$, $0\le B\le 1$ and $|A|\le64$. Reject invalid inputs. Use exact integer counts. The finite inputs fix a real score, a particular floating implementation of that score and a deterministic order, including ties on the smallest passage number. Prove a safe upper bound **on that implementation** with an explicit numerical allowance. Use a short odd series for log on a reduced interval to put an error bound on that operation too. Document each rounding assumption. Count cases in which the interval also proves the same top set and order for the real formula on the supplied inputs.

This does not certify projection, exponentiation, quantization or identity with the original high-dimensional field. Compare separately with the rankings recorded before the new rounding rule. A change there counts as a change even if the new finite search is internally exact.

## Search and audit

Precompute sparse counts in both orientations. Build one score upper bound per paragraph from the aggregate type response. Use no additional pair information, one strong type or the four chosen strong types. In the latter cases constrain the allocation using lower bounds from postings. Process passages in descending order of the resulting conservative bound. Stop only when the unopened bounds fall strictly below the current eighth score. We may spend more for a real-arithmetic certificate. Return the ordered eight, their computed scores and the number of opened words and paragraphs. Use a fresh threshold for each request.

Test on the earlier four titles first and then the other sixteen. For both question modes require equality of results, including order and numerical scores, with the direct native read of the finite score. Independently check every bound against every full score and compare with the stored original rankings. Record departure from the simulation, worst slack, real-score certificates and the number of interactions, including the cost of the new index. Report the four-type setting as primary even if another setting is quicker. The goals are **no changed results** relative to direct evaluation, **at most half** the counted interactions on the larger titles and eventually **at least twice** the speed of the cheapest competitive path. No restriction to questions that have known evidence or those with positive margins.

## How to interpret a timing

A subsequent measurement must time real searches without the audit, compare optimized direct reads, include building type responses, and disclose which steps are shared, excluded or paid in advance. Isolate time starting at the prepared matrix from time starting with the question. Record one-time indexing, query costs, space and the effect of contention separately. End-to-end claims require a competitive alternative of comparable quality with the same access to the source and all required query encoders charged. A reduction in counted interactions alone does not meet the latency goal.
