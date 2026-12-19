# One more bit per position recovered many answers for both readers

**No advantage for evolution on the six primary outcomes.** At 13 bits per position the coupled field verified 396 answers, up from 337 at [12 bits](turn-held-12.md). The strongest direct method reached 399, up from 338. The extra observations improved the record. A direct writer with the same observations still produced lower state error and recovered more literal windows at every width.

[Prespecified plan](turn-registered.md) · [Frozen inputs and code](turn-lock.json) · [Verification](turn-held-13-audit.json) · [Totals](turn-held-13-summary.csv) · [Intervals](turn-held-13-comparisons.csv) · [Receipts ending in -13](turn-held/)

## All 261 held DROP passages

All 3,393 packets passed verification. Each costs 32 bytes plus 13 bits per position rounded up to whole bytes. Keep all 69,122 pieces and 1,297 questions. State error uses the energy after centering each target by its own column means. The same eligible direct selector led on each observed primary outcome. In each of 10,000 paired draws of 258 source groups, the reporter reselected the best competitor for each metric. Positive differences favor the field. The last column covers the 18 prespecified comparisons across all three rates.

| Outcome | Field | Strongest direct | Gain in points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| State error | 8.842% | 7.995% | −0.847 | [−1.100, −0.623] | [−1.254, −0.526] |
| Answer, words and position | 396 | 399 | −0.231 | [−0.845, 0] | [−1.271, 0] |
| Literal 48 | 297 | 322 | −1.928 | [−3.293, −0.836] | [−4.125, −0.421] |
| Literal 112 | 155 | 182 | −2.082 | [−3.589, −0.879] | [−4.623, −0.382] |
| Literal 224 | 41 | 58 | −1.311 | [−2.564, −0.358] | [−3.556, −0.078] |
| Equal-weight view mean | 12.670% | 14.444% | −1.773 | [−2.887, −0.899] | [−3.617, −0.524] |

An independent row estimate had 9.521% error, giving a 0.679 point advantage [0.284, 1.079] for the field against that one rival. One direct exchange reached 8.536% and 397 answers. The separate 48-step Euler check returned the same set of 396 successes. The best generic state codec on verified answers was residual quantization with five. All 1,297 questions have an [attainable span](turn-held-13-bounds.json) under the length constraint, yet full states verified just 406.

## Which words changed?

The [replayed examples](turn-held-13-examples.json) include both directions of error. The field and selector had [394 successes in common](turn-held-13-cross.json). The field alone got two in this comparison. Both were also correct under another eligible direct map. The selector alone got five. Against full states the field preserved 392, lost 14 and gained four. The selector preserved 396, lost ten and gained three.

* Both readers located the receiver at pieces 85–87 of passage 8. The selector read **Devin Hester**. The field read **Devin Hilk**. [One extra measurement](rates-hester.md) explains the change from the lower rate.
* In passage 65 the field reconstructed **Toi pirates**. The selector gave **Iti pirates**. Independent rows and four other direct readers also got it right.
* On passage 0 both chose Telenor when the question asked about Mtel and Vivacom. The same answer occurred with full states.

The field recovered 68,702 pieces and all pieces of 95 passages. The selector recovered 68,772 pieces and 116 whole passages. The full-state readout got 69,121 pieces, 260 complete passages and 404, 309 and 115 literal views at the three levels.

## What changed between the two rates?

This [follow-up](rate_transition.py) on scored data is exploratory. The [transition counts](rates-held-12-13.csv) require identical sources, targets, questions and uncompressed responses between rates. Among the 1,297 questions, the field retained 313 successes, gained 83 and lost 24. **Every loss occurred in a passage with less squared error and more correct pieces.** Six losses had been correct using the full states. The other 18 had succeeded only under compression at the lower rate. The higher rate moved the predicted answer span in 21 of the 24 losses. The selector, held as one policy across rates, gained 79 and lost 17.

The field's net change was +4.549 points [2.937, 6.381]. The best observed direct method changed from six exchanges to the selector and gained 4.703 [3.058, 6.344]. Reselecting the strongest direct method at each rate on each paired draw gives a [change in the field's relative margin](rates-held-12-13.json) of −0.154 [−0.686, +0.548], simultaneous [−1.121, +0.932] over 15 exploratory contrasts. This comparison has no bearing on the prespecified count of wins.

## Resource ledger

[Components](turn-held-13-bytes.csv) · [Timings and memory](turn-held-13-costs.csv) · [Public training and weights](turn-registered.md#candidate-records)

One full set costs 120,792 bytes versus 309,024 UTF-8 bytes. The field paid 8,352 header bytes, 60,932 region bytes and 412,064 sign bits. This is 8,694 more bytes than at the lower rate. No observations are free. Shared encoding took 11.15 seconds. The field spent 254.16 seconds writing and 305.10 reading, including 35.94 for 12,528 derivative calls and the state reconstruction. The direct selector took 608.98 seconds to write with shared preprocessing, or 1,258.02 with separate preprocessing, and 290.74 seconds to read. Its state reconstructions used 606 calls and 17.14 seconds. Peak writer and reader RSS reached 1,429,078,016 and 1,398,095,872 bytes separately. These are measurements on a shared machine.

Keep the prespecified 16-bit panel unchanged. For the [single-site failure](rates-hester.md), distinguish a measurement that contradicts its own target from an interaction that corrupts an otherwise correct observation. Neither this panel nor a later exploratory repair can establish general negation or counterfactual fidelity.
