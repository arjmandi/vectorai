# Restoring Daniel’s location by postponing movement actors

**Seen-source forensic replay.** Changing the allocation restored all 42 missed edited pairs and 136 benchmark requests for the ODE. A mean lookup from paid events matched it on both measures. The four-layer direct stack with the old state profile still reconstructed the embeddings more accurately. This falsifies the explanation that the recovered location needed the ODE.

## From discordance to an intervention

[Original discordances](window-discordance.json) showed ten original questions and one edited pair verified by the ODE when the best fixed aggregate direct reader for that metric failed. Fourteen questions and two pairs went the other way. Another eligible direct reader got each of those eleven ODE successes. [Error traces](window-failures.json) attributed 136 of the ODE's 153 missed originals and all 42 missed interventions to incorrect support. The remaining 17 were transfers for which even the interpreter supplied with literal facts chose the wrong evidence.

One tempting example was “Is Daniel in the garden?” after 3,934 statements. The original source said “Daniel moved to the garden.” and the edit said “Daniel is not in the garden.” A correct yes and no can arise even when a reader never received the room.

The [six-way substitution](window-alias.json) varied only the room in the affirmative source and encoded each version independently. Every teacher fact was correct. Within each of the five tested methods, all six packets were byte-identical. The ODE guessed garden for all six. Its answer was right once, the point reader was right five times, and both could verify the supporting fact once. A shared deterministic reader receiving the same question, prefix and packet must give the same support fact in every world. With a uniform prior a randomized decoder has the same 1/6 ceiling in expectation. This applies to this six-way test, independently of any row equivariance assumption.

[Protecting locations](reserve.md) turned the six identical packets into six distinct packets per method. [All 30 restores](reserve-alias.json) recovered the right fact, evidence and answer. Per version, the header used 32 bytes, the three coarse event streams 626, 607 and 231 bytes, and the 1,064 protected locations 344 bytes. The last 208 bytes kept 832 of 1,052 transfer-task movement actors. Dropping 220 actors is a real loss for other questions. Task 5 gift roles remain separate.

## Seen collections, 2,048 bytes per record

The original 24 groups and edits were re-encoded against matching teacher hashes. The 10,000 paired source draws use the same nine simultaneous tests as [the frozen comparison](window.md). The best direct method is reselected inside every draw from both new and old controls. Gains are percentage points in the ODE's favor. They describe this sample after its failures had already been studied. See the [outcomes](reserve-scores.csv), [intervals](reserve-comparisons.csv), [costs](reserve-costs.csv) and [raw paired cases](reserve/).

| Outcome | Prior ODE | Revised ODE | Best direct | Revised vs direct, 95% |
|---|---:|---:|---:|---:|
| Original verified | 22,887/23,040 | 23,023/23,040 | 23,023/23,040 | 0 [0, 0] |
| Both verified | 4,566/4,608 | 4,608/4,608 | 4,608/4,608 | 0 [0, 0] |
| Original relative root error | 50.616% | 50.610% | 50.161% | −0.449 [−0.524, −0.373] |
| Edited relative root error | 50.656% | 50.650% | 50.245% | −0.405 [−0.486, −0.321] |
| Neighbor change error | 96.883% | 96.235% | 96.247% | +0.012 [−0.022, +0.036] |
| Original wording | 10,663/91,798 | 10,661/91,798 | 15.082% | −3.468 [−3.702, −3.289] |

Against its own earlier allocation the ODE gained 0.590 [0.026, 1.363] points on original requests and 0.911 [0.043, 2.040] points on pairs. Within the new allocation alone the direct stack obtained 50.526% original error. No adjusted primary contrast passed. The new reader kept 3,829/3,829 original denials with zero insertions. It verified all compositions and polarity questions and 7,663/7,680 original transfer questions. This rule assumes that gift questions ignore unrelated movements. It is unsafe to extrapolate that preference to general text.

Across 48 versions, the [audit](reserve-checks.json) found no shortfall on protected rooms. Eight versions omitted a total of 894 movement actors. The [additional shared model](reserve-train.json) was 7,261 bytes and fit on the previous training split. Original-record mean fit after encoding was 0.400 s and isolated read was 0.300 s for the ODE and 0.210 s for the mean. Peak resident sizes were 2,050,850,816 bytes for writing including the encoder and 292,159,488 for the common reader process. The 32-step double-precision check disagreed on 24 decoded facts and 12 clauses across versions with maximum relative difference 0.000203. Verified counts stayed fixed. All public heads, training and reference solver settings are as described in [the joint-context design](window.md).

## What remains open

[Holding the ODE's old allocation fixed](window-transfer-comparisons.csv), the 42,853 neighbors with unchanged local inputs showed 91.054% change error versus 91.082% for the matched 16-layer direct reader. The exploratory paired gain was 0.028 [0.006, 0.049] points. This restricted comparison removes the direct writer's choice of allocation. With the full controls and population the contrast was inconclusive. The [per-group changes](window-transfer.csv) also show spillover to unedited windows when a global budget shifts. Test a new mechanism on other sources and keep the full comparison primary.
