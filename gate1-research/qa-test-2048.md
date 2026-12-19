# A right answer after a wrong year

**Both systems verified 346 of 1,436 textbook answers.** The field and a direct reader with one frozen conditional message got exactly the same questions right. The single extra success over uncompressed states came from breaking a year in the passage. The strongest direct state reconstruction had lower error. Neither of the two primary tests passed.

[Protocol](qa-registered.md) · [Frozen dependencies](qa-lock.json) · [Packet audit](qa-test-2048-audit.json) · [All outcomes](qa-test-2048-summary.csv) · [Paired comparisons](qa-test-2048-comparisons.csv) · [Receipts ending in -2048](qa-test/)

## All 374 held textbook passages

The 13 independent fits per input produced 4,862 verified packets of 2,048 bytes each. A selector uses the already paid method code of its chosen direct packet. All 234,425 wordpieces and all 1,436 questions remain in the denominator. The 10,000 paired resamples use 323 source groups and reselect the best eligible direct rival on every draw. The simultaneous limits cover the eight planned primary comparisons across two corpora and two rates. Positive differences favor evolution.

| Outcome | Field | Strongest direct | Gain, points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Relative state error | 1.938% | 1.880% selector | −0.058 | [−0.075, −0.042] | [−0.082, −0.037] |
| Answer, words and position | 346 | 346 one | 0 | [−0.289, 0] | [−0.454, 0] |

The paired interval on verified answers extends below zero because a different rival can win a resample. The [cross counts](qa-test-2048-cross.json) give the same 346 successes for one, stack, tied, deep and iter16. There were no field-exclusive successes. The field reconstructed 234,070 pieces and 159 complete passages. The selector recovered 234,083 and 164. The best generic state codec, residual quantization, reached 64.904% state error and five verified answers. The powerful public lexical prior and allocation strategy are available to direct readers too.

## A one-word replay after scoring

On passage 5, a question about the 2004 Boxing Day tsunami expects **Indian Ocean**. The full-state readout got all 500 pieces correct but picked [14, 38). Both compressed readers changed only the year at position 45 from **2004 to 2002**. Their fresh reads returned the right ocean at [164, 166). This verified span omits the corrupted premise.

A [controlled intervention](qa-test-2048-year.json) held every other input and the question batch fixed. Replacing the same piece by each year from 2000 to 2009 returned [164, 166) for **all nine wrong years**. Only 2004 yielded the longer, incorrect range. Replays of 2004 and 2002 matched the saved traces on every question in this passage. The year thus suffices to flip this answer. This example does not identify which attention component caused the flip.

Across the whole corpus the head on uncompressed states verified 345 questions. Giving the grader's copy of this head the exact words gave 344. For 307 passages its inputs were already identical. On the other 67, two response locations changed and one verified answer was lost. This [exploratory control](panel_year.py) runs after grading and never enters a deployed record or read. The full-state count provides a reference. A damaged passage can score higher under this metric.

In [another example](qa-test-2048-examples.json), both readers returned “600 million years ago” at [304, 308) for the earliest fungi. For a classification question they preserved the target **plants** but chose “scientists classified fungi as members of the plant kingdom”. This related wording at [109, 118) fails exact verification under the fixed rule.

## Why literal views always failed

At 48, 112 and 224 words the field recovered 328, 295 and 240 normalized windows with evidence. The strongest direct counts were 330, 297 and 244. The uncompressed readout produced 338, 328 and 300. All literal counts were zero.

The [annotation audit](qa-test-2048-bounds.json) enumerated every allowed span of at most 32 pieces. A verified output must reproduce the gold pieces at that position, and the same pieces must detokenize to an accepted normalized response. Only 1,397 questions permit this. For example, “9.2” comes back as “9. 2” and the scoring rules separate the digits. All 39 impossible cases remain.

A successful window must also have the gold boundaries and exactly the gold pieces. Its detokenized string is therefore fixed. At **every** feasible answer location on this sample the decoded window differs from the literal source at each available size. The resulting zero upper bound applies to this uncased protocol even with perfect embeddings. A different surface representation changes this assumption. The [cased test](turn-held-12.md) measures that possibility on a different population and budget.

## Costs

[Byte totals](qa-test-2048-bytes.csv) · [Per-passage costs](qa-test-2048-costs.csv) · [Model and calibration](qa-registered.md)

Each set of field records used 765,952 bytes. Headers used 11,968 bytes, ordered regions 207,423, signs 4,319,520 bits and padding 6,621 bytes. Raw UTF-8 totaled 1,097,370 bytes. On 89 passages the packet equaled or exceeded the source. Shared encoding took 9.14 seconds. Mean fit and read times per passage in seconds were 4.627 and 2.800 for evolution, 0.745 and 0.846 for one, and 13.750 and 0.970 for selection. Selection includes all independent fits. Reusing the common setup gives an estimated 12.426 seconds per passage. Writer and reader peak RSS reached 1,626,554,368 and 1,567,555,584 bytes separately. These timings include competing work on the machine.

Keep the lower-rate and transfer comparisons unchanged. Record the lost premise alongside answer correctness. In the [separate date intervention](counter-pilot.md) both versions must return the correct year and location.
