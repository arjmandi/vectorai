# Restore one interaction in the sparse reader

[Primary question](HORNBEAM.md) · [Earlier cache experiment](evidence/ASPEN.md) · [Candidate positions](POPLAR.md)

Before any new device output or grades. ASPEN already sent passage-only messages during long blocks of layers. On the adapted reader the full passage cache reached 84.59 answer F1 at quarter passage work. The separate adapted model with the two live transmissions reached 86.91. Sending freshly computed full-pair messages only in the last six layers of ASPEN gave a larger gain than only in the first six. For this reason add a **secondary** experiment at depths 7 and 9 with the late surviving words. Keep the primary selection over 1, 3 and 5. No late-depth result can replace it.

## Numerical experiment

Use the MLX implementation and the original float16 weights, in the same blocks of up to 32 pairs sorted by packed length. Use two passage rates, five insertion depths, and seven rules at each. A full-span control, an adapted full-span control and both no-restoration rates are shared checks. Compare them to the historical predictions including actual addresses. Store the selected source and endpoint records locally. Recompute the complete experiment independently with the same operator and order.

- **Masked** gives every absent position zero attention using the enlarged mask. This checks the change of arithmetic layout.
- **Document** uses the independently stored passage state.
- **Mean** adds the average observed change over the surviving **passage** words. **Nearest** adds the nearest change, preferring left on ties.
- **Harmonic** uses the linear interpolant of the changes at live passage words, copied at both free ends. **Half** halves the addition.
- **Fresh** uses the state produced by a separate joint calculation through the insertion depth. No alignment, grade or condition can select a target passage. Only diagnostic scores and direct comparisons use this expensive intervention.

Each method sees the same surviving words. Gather restored states only for masked-out document locations. Project only their additional keys and values. Reassemble key columns in their original positions. At trimmed inputs discard these experimental responses and use the exact no-intervention answer, recording the cost of the fallback. Measure root mean square differences from the fresh hidden states at missing positions and from the fresh-message attention result on surviving positions. These diagnose different sources of error. The fresh arm's live rows are still sparse.

## Checks and charges

Use the first 16 tuning requests for the engineering pilot. Check exact interpolation on synthetic constant and linear offsets, equal neighbor distances, missing left and right observations, question and separator exclusions, a no-omission input, trimmed passages and incompatible shapes. On a small real float32 batch compare masked restoration against the unexpanded calculation, and compare the enlarged attention to an explicit head-by-head softmax. Perturb values hidden under the mask. Require maximum absolute attention difference below 0.003 in these tests. Record float16 layout drift and all changed responses. Any inexact repetition or tolerance failure requires investigation before grading.

Let $d=384$. Report the same multiply counts as [POPLAR](src/poplar.py), plus two $d$ by $d$ projections per restored location and $2d$ multiplies for each new query-key pair. In the actual enlarged layout the projected positions are packed to a multiple of eight. Include the separate prefix and suffix for any paid diagnostic and truncated fallback computation. Also record the elementwise multiplications for interpolation and mean formation, memory per document position, the number of source tokens prepared, and elapsed seconds separately. Given the same amount of work, let earlier readers compete using **both** active and padded counts. Keep masked, fresh, unadjusted document, mean and nearest controls. For the primary quality comparison allow direct controls at both early and late depths at a quarter of passage work and the previous policies that fit both arithmetic budgets. Include [the complete earlier ASPEN, PINE, POPLAR and LINDEN records](evidence/LINDEN.md) as a separate unpriced comparison. Neither arithmetic calculation covers the cost of tokenization, the original ranker, the position forecasts or the complete service.

For each insertion depth build and hold one state per passage token for the whole collection, 768 bytes per position. Compute and release one depth at a time. Full diagnostic prefixes are computed afresh on the paired inputs. If under memory pressure use smaller blocks with a new numerical comparison and disclose this change. Report hardware time with contention as a development diagnostic only. This experiment assesses the information in a correction field, not twofold live service cost.
