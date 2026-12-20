# All three DROP rates are complete

**The coupled field and every same-measurement direct reader verified the same 406/1,297 answers at the highest rate.** That is also the exact set recovered from uncompressed states. The field had zero state error on 256/261 passages, and a direct selector did on 258. On 874 of the 891 field failures the states and every recovered piece were already correct. More accurate integration cannot fix those 874 responses at the same endpoint and with the same question head.

[Registration](turn-registered.md) · [Frozen dependencies](turn-lock.json) · [Receipts ending in -16](turn-held/) · [Packet audit](turn-held-16-audit.json) · [Full results](turn-held-16-summary.csv) · [Answer overlap](turn-held-16-cross.json) · [Paired uncertainty](turn-held-16-comparisons.csv)

## Highest rate

All 3,393 records were checked. Each costs 32 header bytes plus 16 bits for every one of its input positions. The field and a direct selector each spend 146,596 B over the 261 passages, compared with 309,024 source bytes. Include all 69,122 positions and all 1,297 prompts. Resample 258 source groups in pairs 10,000 times, seed 554071. Recompute the best eligible rival per draw. Limits in the final column cover all 18 registered comparisons across three rates. Positive favors evolution.

| Outcome | Field | Strongest direct | Gain in points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Centered state error | 0.570% | 0.349% | −0.221 | [−0.529, −0.0006] | [−0.718, 0] |
| Verified | 406 | 406 | 0 | [0, 0] | [0, 0] |
| Literal 48 | 403 | 403 | 0 | [0, 0] | [0, 0] |
| Literal 112 | 306 | 308 | −0.154 | [−0.512, 0] | [−0.825, 0] |
| Literal 224 | 114 | 114 | 0 | [0, 0] | [0, 0] |
| Mean zoom | 21.151% | 21.203% | −0.051 | [−0.171, 0] | [−0.275, 0] |

The direct selector had the smallest observed state error. A local row decoder tied it on all five semantic and literal outcomes and had higher error (0.755%). Exact empirical ties give point intervals under this bootstrap. They establish no population equivalence. There were zero simultaneous field wins here, zero at [13 bits](turn-held-13.md), and zero at [12 bits](turn-held-12.md).

## Inspecting the residual errors

[Remaining positions](turn-held-16-residue.json) · [Recomputation](turn_residue.py) · [Response examples](turn-held-16-examples.json) · [Reachable intervals](turn-held-16-bounds.json)

The field recovered 69,117 pieces, the direct selector 69,119 and the full-state decoder 69,121. The complete list of five field errors follows. Positions are zero based.

| Passage | Position | Source → field | Literal windows lost versus full states |
|---|---:|---|---|
| 9 | 270 | 6 → 5 | None |
| 107 | 250 | Quote then period → period then quote | One each at 48, 112 and 224 |
| 151 | 115 | Red → Black | Two at 112 |
| 205 | 256 | dip → channelAvailability | None. The full-state projection failed here too |
| 222 | 180 | an → a | None |

In passage 151 the row decoder and selector preserved “Red”. This one substitution accounts for the two-window difference at 112 words. On passage zero, at 412 B, the question asks which operator has more users, Mtel or Vivacom. The field and row decoder both recovered the entire passage and the annotated “Mtel”, but the question head selected “Telenor”. All 1,297 records have an attainable annotated interval. That is a structural check only. The reader still needs to choose the right one.

## Did the added precision help?

[13 → 16 counts](rates-held-13-16.csv) · [Paired differences](rates-held-13-16.json) · [12 → 16 counts](rates-held-12-16.csv) · [Paired differences](rates-held-12-16.json)

At an additional 25,804 B over the 13-bit panel, the field retained 392 verified responses, gained 14 and lost four. Every loss was a lower-rate success missed by the full-state reader. On each one both state error and recovered piece counts improved at the higher rate while the predicted span moved. The field rose by 0.771 points [0.082, 1.580]. The best observed direct method rose by 0.540 [−0.091, 1.164]. Reselecting the strongest rival at both rates changed the field margin by +0.231 [0, 0.838], simultaneous [0, 1.258]. From 12 bits the field gained 88, lost 19 and retained 318. These transitions are exploratory.

## Storage and resource costs

[Byte ledger](turn-held-16-bytes.csv) · [Elapsed times](turn-held-16-costs.csv) · [Training and public weights](turn-registered.md) · [Interrupted runs](restart.md)

A field policy spends 8,352 header bytes, 60,932 region bytes and 618,496 sign bits. There was zero padding. The shared encoder took 12.94 s. The field used 287.31 s writing and 336.47 s reading, including 38.32 s for state recovery with 12,528 derivative calls. The selector used 705.58 s writing when sharing setup, 1,445.69 s with separate setup, and 323.60 s reading. The single row policy needed 230.34 s and 323.62 s respectively. Separate peaks were 1,527,660,544 B for the writing process and 1,462,599,680 B for the reader. Timings reflect a shared host and successful writes only.

**Decision.** Keep the high-fidelity measurement result. This family did not earn a dynamics advantage. A new task needs a reader that reliably resolves the relevant relationship on uncompressed inputs, plus an explicit record of how many errors remain attributable to compression.
