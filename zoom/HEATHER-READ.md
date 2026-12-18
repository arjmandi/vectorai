# Can we store model attention and still identify which word would win?

[Research question](HEATHER.md) · [Unmarked inputs](evidence/HEATHER-INPUTS.md) · [Device rehearsal](evidence/HEATHER-PILOT.md) · [Storage bound](THEORY.md#1045-which-attention-choices-cannot-change-when-the-record-is-rounded)

## Fixed observations

Follow the already registered pilot implementation at depth five. Use each of the 30 separate requests per book from the 24 fitting, 16 development and 60 previously studied comparison books. Use the same frozen rankings and never consult the reference marks. Each request gets the first five *original* passages from its own book. With one layer cache for each unique physical location in a book, prefill the source, then the neutral suffix and the actual suffixes in separate branches. Use explicit causality, with every branch seeing its own text. Share no state between books. Charge every request to its location, with separate costs for constructing the shared prefix, the fixed response, the actual response, the field, checking and storing features and the remaining overhead.

The [pilot study](HEATHER-PILOT.md) defines the eight channels at each word for four layer bands and two probes. The outside entry also holds subword tokens made entirely of spaces. Use all heads individually for nonlinear statistics before averaging, with the original 2, 4 and 16 interval observations. Retain the answer-header probe separately. Use the **same calculated inputs** for the direct and path methods. Raw attention and a contrast based on [SAGE, equations 2 and 5–6](https://arxiv.org/pdf/2604.15583#page=5) are required comparisons. We adapt the paper's fixed contrast to these word addresses. We will not interpret two different models' scores as a direct replication.

This choice gives 15,000 pairs and 5,917,822 source words. The rehearsal checked prefixes as long as 3,400 tokens. The full input reaches 7,555, so the numerical checks continue for every passage. Use the fixed storage scaling below to protect small probabilities within the storage budget.

## Rounding and the most influential word

Use binary16 after scaling every coordinate by 512, with float32 decoding and a separately stored original address for every passage. Verify every coordinate against the exact absolute plus relative error bound. Check normalization, the monotonicity of the three nested excursion features at every word, the identity of the neutral scores among repeats and the mapping to the integer inputs. Include all zero and underflow counts, the maximum discrepancy, sum of squares and the maximum mass error. The original source stays intact.

For the request probe sum subword scores within each word. Average equally over the four layer bands. Multiply by the number of source tokens in its passage, before comparing across passages. Take the contrast by subtracting the neutral channel from the question channel. Evaluate the top word for this contrast and the other seven scores, resolving exact ties by the frozen order of passages and words. Exclude the outside entry from candidates. Report how many of the 3,000 choices per score actually changed on rounding and how many could be certified as unchanged using only the rounded values. A certification has to hold against every competitor in that request, including competitors from other passages.

## Independent checks

Create fresh verifiable files by book. Open and verify all files against their inputs and sealed digests. Separately repeat one question-passage pair per book from the first sixteen hexadecimal digits of the input hash modulo the number of pairs in question-major order. Use the opposite suffix order, require all pre-storage word feature bytes to match, then verify every stored value for this pair. Keep clocks for that check separate. Report the model and any concurrent work. This study tests measurements on a queue. It provides no evidence yet for accuracy, end-to-end speed or semantic fidelity. Separate plans must freeze fitting, placement and the test comparisons before grading.
