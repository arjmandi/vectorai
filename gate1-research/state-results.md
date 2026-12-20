# A better word decoder on the same records

**The decoder repaired 56 errors at 512 B for the field, and the same 56 for a single direct update.** Both recovered all 6,400 pieces. The 224-word count rose from 20 to 32 out of 40 for each. The other eight questions lack enough words even in the original excerpts. At 448 B the field still lost the original “not” at position 67, rendering it as “never”. Even a perfect inverse of a damaged reconstruction can return the wrong wording.

[Full-state diagnosis](state-reference.md) · [Readout rule](state_head.py) · [Isolated worker](state_reader.py) · [160 packet receipts](state-dev/) · [Totals](state-summary.csv) · [Paired limits](state-comparisons.csv) · [Audit](state-audit.json)

## Fixed observations and fixed prompts

The [checked writer](front.md) produced four independently serialized methods per document and byte limit. They use the same angular measurements, with different paid method tags and a common [UTF-8 path constraint](string.md). The five development sources have four versions each. For each packet the worker computes a contextual state array. Both lexical projections receive only that array and the public assets. They have no direct access to the first choices or the original target. The grader checks those quantities separately.

The second projection uses an adjoint proposal, accepting it only after an exact forward match to the supplied states and a strictly positive initial discrepancy. All 160 old and new state errors agree by construction. The new readout recovered the exact first choices on all 160 records, including the mistaken ones. Across both rates and all methods, 64 of 160 reads changed, affecting 294 positions. All 294 changes removed disagreements with the initial choices. This is a sample property. Distinct inputs can in principle produce the same states.

| Bytes | Reader | Error | Pieces, original → checked | Verified binding | Exact 48 / 112 / 224 words after check |
|---|---|---:|---:|---:|---:|
| 448 | Field | 41.594% | 5,685 → 5,705 | 35/40 | 0 / 0 / 0 |
| 448 | One direct update | 38.769% | 5,748 → 5,768 | 36/40 | 0 / 0 / 0 |
| 448 | Direct recurrence, exact | 43.519% | 5,628 → 5,636 | 40/40 | 0 / 0 / 0 |
| 448 | Eight phase updates | 40.502% | 5,718 → 5,738 | 35/40 | 0 / 0 / 0 |
| 512 | Field | 0% | 6,344 → 6,400 | 40/40 | 40 / 40 / 32 |
| 512 | One direct update | 0% | 6,344 → 6,400 | 40/40 | 40 / 40 / 32 |
| 512 | Direct recurrence, exact | 4.024% | 6,336 → 6,392 | 40/40 | 36 / 36 / 24 |
| 512 | Eight phase updates | 0% | 6,344 → 6,400 | 40/40 | 40 / 40 / 32 |

The original 512 B projection replaced “complication” with a newline in the second original excerpt. It produced 32, 32 and 20 exact spans for each method. No binding count changed under the repair. The open neural readout verified zero of 40 for each method under either projection. The successful scores here depend on the syntax-specific prompt head.

## Uncertainty and costs

[Per-rate debit and state limits](state-debit.json) · [Timing](state-costs.csv) · [Original writes](front-records.json) · [Replay](REPLAY.md)

The five source quartets are the paired units in 10,000 resamples with seed 895404 plus the byte cap. Reselect the best of three direct rivals for each comparison. At 448 B the checked field's piece margin was −0.984 points [−2.188, 0] and its verified margin was −12.5 [−27.5, 0]. At 512 B both margins were zero [0, 0]. Relative to its own original projection at 512 B, the field gained 0.875 points [0, 2.500] on pieces and 30 points [0, 70] at 224 words. No positive simultaneous lower bound across the 72 exploratory head comparisons. The two separate state checks gave a field advantage of −2.825 points [−7.236, −0.370], simultaneous [−7.832, −0.308] at 448 B, and zero [0, 0] at 512 B.

The 20 writes per policy cost 8,960 or 10,240 B. Both include 640 header bytes and 5,070 region bytes. There were 26,000 or 36,240 measurement bits and no padding. The shared input encoder took 1.28 s and the checked writer took 25.70 or 26.65 s. At 512 B, the field took 8.97 s for state reconstruction, 8.85 s for the original lexical projection or 18.82 s for its replacement, plus 12.34 s for the new question pass. One direct update took 3.41, 8.92, 18.75 and 12.01 s respectively. The common worker peak was 1,596,145,664 B and the grader peak 596,361,216 B. No weights changed.

Use this check to separate measurement errors from projection errors in subsequent development work. Keep the registered readers fixed. The next question is how much of the successful 512-byte sign stream can be coded within 448 bytes, with all conditioning reproduced by the reader.
