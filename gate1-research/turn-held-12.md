# Cased questions at 12 bits per position

**None of six primary tests passed.** Shared evidence from other positions improved reconstruction over decoding each position alone. One direct exchange already matched the improvement. The best direct writer recovered more wording and produced lower state error.

[Prior contract](turn-registered.md) · [Software and asset lock](turn-lock.json) · [Audit](turn-held-12-audit.json) · [Counts](turn-held-12-summary.csv) · [All comparisons](turn-held-12-comparisons.csv) · [Source receipts ending in -12](turn-held/)

## All 261 held DROP passages

Every writer received the same 69,122 contextual positions in 261 independent inputs. The budget was 32 bytes plus 12 bits per position rounded up for each record, 73–1,352 bytes each. All 3,393 saved packets were verified. All 1,297 questions count, including those whose passages cannot support a requested window. Positive differences favor evolution. Error uses the column-centered energy within each passage for the denominator. The 10,000 paired draws keep all 258 source groups intact and reselect the best direct policy separately for each draw and endpoint. The last column adjusts for the 18 prespecified comparisons across all three rates.

| Outcome | Field | Strongest direct | Gain, points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| State error | 22.811% | 22.348% selector | −0.463 | [−0.581, −0.352] | [−0.650, −0.298] |
| Answer, words and position | 337 | 338 fast | −0.077 | [−0.757, +0.080] | [−1.228, +0.230] |
| Literal 48 | 80 | 87 selector | −0.540 | [−1.554, −0.077] | [−2.185, 0] |
| Literal 112 | 10 | 15 selector | −0.386 | [−1.127, 0] | [−1.645, 0] |
| Literal 224 | 2 | 3 selector | −0.077 | [−0.259, 0] | [−0.418, 0] |
| Equal-weight view mean | 2.364% | 2.699% selector | −0.334 | [−0.850, −0.030] | [−1.155, 0] |

The independent row estimate had 25.021% error, a field advantage of 2.210 points [1.840, 2.591]. A single direct exchange reached 22.715% and six exchanges reached 22.794%. The direct selector chose a single exchange on 117 passages and independent rows on 69. The five generic state codecs had lower lexical fidelity. Their best verified result was 6/1,297 with residual quantization. Treat that gap as evidence for the specialized lexical compressor and its public prior. It gives no evidence that evolution earned the gain. The 48-step Euler check returned 338.

## Which fact survived?

The [replayed examples](turn-held-12-examples.json) include both directions of disagreement. The [paired counts](turn-held-12-cross.json) give 336 successes in common with the six-exchange reader, two exclusive to that reader in the comparison and one to the field. None was unique to the field across all direct alternatives.

* In passage 90 the source asks who scored more field goals. Both kept **Rian Lindell** at positions 94–97. The direct answer used that span. The field chose “Olindo Kee” at 122–125. Correct text at the true location was insufficient for correct selection.
* In passage 118 the field correctly returned **Sophia** as the earlier death. Six exchanges overran the answer by five pieces. Independent rows and two other direct readers also answered correctly.
* The complete uncompressed representation verified 406 answers. The field retained 318, lost 88 and gained 19. In passage 1, both competitors changed **Gao** to **Gio** in the reference work's title and selected a longer, incorrect passage. The exact states got it right. In passage 0 even exact states chose Telenor when the question asked about Mtel and Vivacom.

An [annotation-only test](turn-held-12-bounds.json) finds an attainable answer range for every question under the 32-piece limit, given an ideal span choice and exact pieces. The fixed readout still misses 891 questions with full states. Raw windows pose a second problem. Exact states returned 404, 309 and 115 at the three levels. The field recovered 66,571 pieces but only nine complete passages. The selector recovered 66,703 pieces and ten complete passages.

## Cost and scope

[Packet ledger](turn-held-12-bytes.csv) · [Read and write measurements](turn-held-12-costs.csv) · [Public training and weights](turn-registered.md#candidate-records)

One full set costs 112,098 bytes against 309,024 UTF-8 bytes. The field paid 8,352 header bytes, 60,932 region bytes and 342,512 sign bits. There was no spare payload. Shared encoding took 10.44 seconds. Total fit and read times in seconds were 231.92 and 286.30 for the field, 185.64 and 268.18 for six exchanges, and 560.79 and 268.98 for the selector with common setup reused. Repeating setup would charge 1,148.97 seconds to selector fitting. The field used 12,528 derivative evaluations and 33.25 seconds for its solve component. The selector used 858 calls and 16.09 seconds. The writer and reader processes peaked at 1,419,935,744 and 1,369,030,656 bytes separately. Timings on a shared machine are indicative.

The fixed 13- and 16-bit panels test whether more observations prevent the lost distinctions. Keep the six failures at this rate regardless of subsequent results. This study has no controlled negation edits and supplies no reason to open the solver gate.
