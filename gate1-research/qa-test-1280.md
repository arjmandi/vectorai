# The two readers both preserved “balanced forces”

Only one of 1,436 textbook answers separated the field from the strongest direct policy. On passage 147 the question was *equal and opposite forces that act on the same object*. Both readers reconstructed **balanced forces** at an accepted position. The direct selector took its local fit and the answer head returned [131, 133). Given the field reconstruction the same head chose [736, 749), starting with “both vehicles are moving in the same direction”. The field made 32 piece errors and the local fit made 18. The [isolated replays](qa-test-1280-examples.json) establish a location failure. They do not identify which change caused the head to move.

[Protocol](qa-registered.md) · [Frozen dependencies](qa-lock.json) · [Audit](qa-test-1280-audit.json) · [All methods](qa-test-1280-summary.csv) · [Comparisons](qa-test-1280-comparisons.csv) · [Receipts ending in -1280](qa-test/)

## All 374 held textbook passages

All 4,862 independently fitted 1,280-byte packets passed verification. Each selector read uses one of the paid packets. Its choice depends on the state and public label objective at write time. It sees no questions. Using the full 234,425 pieces and all 1,436 questions, **0 of 2** primary comparisons passed. Positive gains favor evolution. The 10,000 paired draws resample 323 source groups and recompute the strongest direct rival. Simultaneous limits cover the eight planned comparisons across two corpora and two rates.

| Outcome | Field | Strongest direct | Gain, points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Relative state error | 18.0482% | 18.0078% selector | −0.0404 | [−0.0851, −0.0155] | [−0.1052, −0.0095] |
| Answer, words and position | 298 | 299 selector | −0.0696 | [−0.4621, 0] | [−0.6800, 0] |

The [cross counts](qa-test-1280-cross.json) give 298 shared successes, none exclusive to the field, one exclusive to the selector in this pairing and 1,137 joint failures. The 16-step direct update had precisely the same success set as the field. The stack tied on total count but exchanged one question in each direction. The best generic state method here, residual quantization, had 71.1193% error and three verified answers. The powerful public lexical model matters to both leading readers.

The field recovered 222,988 pieces and 88 entire passages. Selection recovered 223,193 and 90. At 48, 112 and 224 words the field recovered 153, 116 and 86 verified normalized windows. Selection reached 154, 119 and 88. The full-state readout got 338, 328 and 300. Literal recovery was zero for all arms. The [enumeration](qa-test-1280-bounds.json) reproduces the [uncased readout limit](qa-test-2048.md#why-literal-views-always-failed). Only 1,397 questions permit a verified answer and none permits any of the three literal windows. Impossible items stay in every denominator.

## What the extra 768 bytes bought

The head on uncompressed states verified 345 answers. At the lower rate the field kept 281 of these, lost 64 and introduced 17 other successes. Comparing the [higher rate](qa-test-2048.md) on the same inputs separates changes in both directions. The table counts a change when verification flips.

| Field at 1,280 → 2,048 B | Questions | Also correct on full states |
|---|---:|---:|
| Newly correct | 64 | 64 |
| Lost | 16 | 0 |
| Both correct | 282 | 281 |
| Both wrong | 1,074 | 0 |

All 16 lost successes occurred on passages with **lower state error and more correct pieces** at the higher rate. In all 16 the predicted span moved. More faithful text can remove a coincidentally correct answer. The previously observed [year intervention](qa-test-2048.md#a-one-word-replay-after-scoring) shows the opposite direction too.

The exploratory [rate comparison](rates-test-1280-2048.csv) estimates a +3.343 point field gain [2.022, 4.755] against +3.273 [1.951, 4.661] for the strongest direct result at each rate. The [difference in gains](rates-test-1280-2048.json) is +0.070 [−0.205, 0.414], simultaneous [−0.373, 0.716] over 16 contrasts. These 10,000 source draws use seed 510723. There is no resolved differential benefit from evolution. Keep the two film transfers unchanged.

## Cost per collection

[Byte counts](qa-test-1280-bytes.csv) · [Timing and RSS](qa-test-1280-costs.csv) · [Training and public inputs](qa-registered.md)

The field spent 478,720 bytes across 374 passages, including 11,968 header bytes, 207,423 region bytes and 2,074,632 sign bits. There was no padding. Original UTF-8 totaled 1,097,370 bytes. On 15 passages the record equaled or exceeded the original size. The common encoder took 17.66 seconds total. Mean fit and read times per passage in seconds were 6.264 and 3.829 for the field, 0.932 and 1.124 for one frozen message and 18.193 and 1.483 for selection with all independent fits. Peak RSS was 1,274,200,064 bytes for the writer and 1,348,255,744 for the worker. Times span concurrent runs and a [restart](restart.md). They provide no isolated service benchmark.
