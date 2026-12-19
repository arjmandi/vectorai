# Can we cut reader time in half after paying for the field?

[Measured quality](evidence/POPLAR.md) · [Padded cost](evidence/SEQUOIA.md) · [All possible groupings](evidence/TEAK.md)

## Contract

Take the same 1,024 questions with two supplied passages on each of the two development groups. Start with token IDs for the reader, previously computed question and document codes for the influence predictor, and resident model weights. Recompute the predictor on every request. Charge for reading the codes, computing the fields and heat updates, selecting positions, grouping, dense projections, attention, gathering rows, the intermediate permutation, wordpiece decoding and the source decision. Report the extra work of preparing the predictor's inputs separately. Retrieval, creating the original features, fitting, tokenizing and grading against human references are outside the timed interval. The test only measures the second-stage reader under the stated input contract.

Fix seven sixteenths of passage work, both final transmissions and the PINE adapted reader. Use original position numbers and allow gaps inside a valid answer. Recompute all selections. Verify the forecasts and compare every predicted interval and source decision with the frozen earlier reader. Report any difference after reordering or changing numerical kernels. Verify the same arithmetic as the earlier studies, including the additional charge for transmitting words.

## Alternatives

Use the original and the adapted full readers in ordinary rectangles, and the original full reader with compact dense rows. Use the filtered reader in four ways. Keep input order sorted by original length or sort independently by the outgoing width at each stage. For each of these, compare rectangular batches with computing the dense operations only on real rows. Keep 32 requests per batch, width alignment eight, half precision, the same device and the same terminal decoder. Do not charge a search for the near-optimal schedule, because none of the deployed strategies will use it.

Test the compact implementation against a full reference on small deterministic examples and verify the integer addresses and permutation separately. Run a small pilot first. Warm up each mode. Use four passes per group in an order followed by its reverse and a rotated order followed by its reverse. Include explicit completion of queued work in the timing. Separate time spent forecasting, selecting, reorganizing, executing and deciding. Preserve request outputs for auditing locally and publish numerical aggregates and fingerprints.

## Main comparison

Choose the fastest filtered schedule on the first group using the median of total times. Use that single schedule on the second group for the main finding. Compare against the fastest full-reader median there. Test for twofold speed with source accuracy and answer F1 each within one point of the original full reader. Also compare to the full adapted reader and report which changes are due to filtering, rounding and the choice of baseline. Treat the observed speed and quality as descriptive, as these are familiar development questions. A gain in this setting would still require open retrieval, independently evaluated quality and measured first-use cost.
