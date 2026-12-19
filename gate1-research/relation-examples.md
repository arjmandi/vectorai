# When an extra newline helps and a river moves

**Two development collections, 19 independently fitted records each.** All predictions were obtained by a worker that saw only the bytes, frozen assets and prompts. Independent selections used eight candidates per reader on the angular measurements. The policy reuses the lowest-loss direct candidate. The uncompressed teacher is a diagnostic. Both examples are single sources, so differences are descriptive. The [registered evaluation](relation-registered.md) uses 52 different collections for both rates.

[All scores](relation-examples.csv) · [Time and memory](relation-examples-costs.csv) · [Pair audit](relation-rehearsal.json) · [Collection 0](relation-dev/00-2048.json) · [Collection 1](relation-dev/01-1792.json)

## Same complete success set, different extra answer

The first collection has 1,275 cased positions, 4,689 source bytes and 45 prompts. For the main field the 2,048 B pay for 32 header bytes, 1,077 region bytes and 7,512 signs. No padding remains.

| Reader | Correct positions | Centered state error | Verified | Exact 48 / 112 / 224 words | Write / read s |
|---|---:|---:|---:|---:|---:|
| Uncompressed | 1,275 | 0% | 30 | 30 / 30 / 30 | — / 8.88 |
| Full field | 1,271 | 1.848% | 30 | 20 / 14 / 4 | 5.83 / 9.70 |
| Independent | 1,272 | 3.236% | 31 | 24 / 13 / 9 | 4.25 / 9.62 |
| Frozen forcing | 1,274 | 0.786% | 30 | 25 / 20 / 17 | 4.24 / 9.13 |

The field preserves all 30 correct full-state answers. The independent reader and the larger frequency prior preserve the same 30 and add one. The independent reader answers “Nizhny Novgorod” instead of “São Paulo” for “What is the city where NMZ is from?” The first is the annotated answer. The full model chose the second. The target text at the correct span is intact in both readings.

[Intervening on all eight subsets](relation-lesion.json) of the independent reader's three errors isolates the cause for this question. Replacing a single newline with two at position 274 makes the QA head pass in four of four cases. Leaving that site intact makes it fail in four of four. Altering positions 122 and 614 cannot account for this contrast. This is a true scored gain under the metric, caused by corruption of a distant separator. More accurate reconstruction alone would lose the gain.

## Missing a relation despite reconstructing the name

The second collection has 1,255 positions, 5,168 source bytes and 53 prompts. Its 1,792 B cover 32 header bytes, 1,076 region bytes and 5,472 signs. The two examples differ in both source and rate. They cannot establish a rate effect.

| Reader | Correct positions | Centered state error | Verified | Exact 48 / 112 / 224 words | Write / read s |
|---|---:|---:|---:|---:|---:|
| Uncompressed | 1,255 | 0% | 38 | 38 / 38 / 38 | — / 9.18 |
| Full field | 1,189 | 26.553% | 31 | 1 / 0 / 0 | 5.49 / 10.02 |
| Four direct updates | 1,189 | 26.544% | 31 | 1 / 0 / 0 | 4.24 / 9.48 |
| Independent | 1,156 | 32.536% | 19 | 0 / 0 / 0 | 3.82 / 8.96 |

Four direct steps preserve exactly the same 31 full-state successes as the field. The best 48-word direct view count is two, from the shorter recurrence updates. Both 112 and 224 words fail for every compressed arm. All five state-only reference codecs get zero verified answers on each collection. They have higher state errors than the measurement codecs, including the independent reader.

One of the seven failures reads “Lawrence River” in place of “Yakima River”. The pieces for “Yakima River” are correct at the required location. This rules out a literal error at the answer itself. The prompt is “What river is Naches River a tributary of?” [All 132 single-site interventions](relation-river.json) isolate one change. The field reconstructs **“Vaches River is”** instead of **“Naches River is”**, changing the initial at position 23. Correcting just that initial moves the response from positions 1,232–1,233 to the right span at 33–35. In the reverse direction, changing the same initial alone breaks the full-state answer. None of the other 65 individual changes passes either test. This establishes both effects on these two backgrounds. It does not exclude interactions among the other errors.

## Where to spend the next bit

The [geometry audit](angular-probe.json) is on the **first** choice before the frozen contextual blocks and second inverse. At position 23 the field gives 57.55% probability to the incorrect initial. Six measured signs are consistent with both candidate directions. The original ranks second. Of 63 initial errors in this collection, 56 agree with every nominal sign on the true direction. Of these, 55 have another compatible candidate. Only 30 of the 63 errors are runners-up. One true direction is absent from the transmitted region entirely. The full read's 66 errors also reflect changes after the lift.

In contrast, three of the four initial errors in the 2,048 B example disagree by more than 0.1 with at least one nominal sign. All three are separators. One can distinguish the causes by reallocating probes to resolve alternative directions at the lower rate, and checking the calibration of the continuous inverse at the higher rate. Neither the agreement test nor the number of compatible directions bounds the true label. The measurement is taken from a continuous mixture whose signs need not match the nominal public vector. [Audit code](angular_probe.py).

## Cost and reproducibility

The write cost includes common packet preparation and that method's independent search. Each read includes all prompts on the reconstructed collection. Both examples used the same worker, with peak process memory 1,743,159,296 B, writer peak 2,014,593,024 B and peak MLX allocation 1,420,767,116 B. MLX can overlap process memory. [All shared assets and amortization](RELATED.md#natural-relation-collections) are separate from the record cap. The measurements are for a shared machine and say little about throughput under service load.

The [replay](REPLAY.md#natural-relations) regenerated all 38 independent records in a separate directory. [Audit](relation-replay-restored.json). A faithful mechanical replay is compatible with scientific failure. Continue with the registered protocols and test the source of the low-rate errors on development data separately.
