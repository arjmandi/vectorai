# Which side of the date model lost the 16 answers?

**Nine required a change of measurement plan alone, two were recovered by either change alone, and five required both changes among the four tested combinations.** Changing only the reader recovered no additional cases beyond those two. This explains the original 16 disagreements between the field and the best local prior. The new combinations lose some previously successful questions as well.

[Original 768-byte result](counter-held-768.md) · [Initial choices](counter-angles.md) · [Read program](counter_cross.py) · [Individual traces](counter-held-cross/) · [All questions](counter-held-768-cross-questions.csv) · [Date sites](counter-held-768-cross-dates.csv) · [Totals](counter-held-768-cross-summary.csv) · [Changes](counter-held-768-cross.json) · [Paired limits](counter-held-768-cross-limits.csv)

## Same records, crossed settings

Use all 34 scored pairs. Each version has two independently chosen plans. The plan includes the measured regions, adaptive sign policy, realized signs and hard or weighted direction lift. For each, change only the reader tag and checksum in the original 768-byte record. Generate all four independent reads per version. The reader receives only the packet and the prompts. Check all 272 outcomes against the state errors of their original fitted candidates and check the two deployment choices against every original location, verification and literal-window result. The crossed arms are exploratory. They do not replace the independently refitted rivals in the registered comparison.

| Saved plan | Applied reader | Centered error | Correct pieces / 34,308 | Both edits / 238 | Both targets / 124 | Verified pairs / 263 | Exact 48 · 112 · 224 |
|---|---|---:|---:|---:|---:|---:|---:|
| Field | Field | 15.509% | 33,690 | 222 | 113 | 136 | 82 · 75 · 75 |
| Field | Prior | 23.949% | 32,976 | 220 | 113 | 129 | 74 · 70 · 54 |
| Prior | Field | 18.213% | 33,536 | 237 | 123 | 140 | 80 · 79 · 75 |
| Prior | Prior | 21.212% | 33,326 | 237 | 124 | 152 | 80 · 80 · 80 |

With the field reader held fixed the other plan corrected 16 edited sites and lost one after the final lexical projection, despite a net loss of 154 correct pieces. It gained 12 verified answer pairs and lost eight. Eleven of the 12 gains were among the original 16 missed by the field. Thus the added date accuracy does not directly translate to extra verified answers.

## What was sufficient in the observed examples?

* In collection 20 a switch to the prior on the field plan recovered the **initial** direction in both versions, but after projection it still missed the changed year. With the other plan, either reader verified both 1928 and 1929 at 391. This plan change alone recovered the pair.
* Collection 26, site 12, has two associated questions. Either single change corrected both. Together with collection 20 and three more sites, these make 11 of the 16.
* All five remaining losses shared site 196 in collection 33. The correct date piece survived each of the four combinations. Both readers on the field plan pointed at [265, 268) in each version. Changing plan alone moved the first response to the correct [196, 197), while the second moved to [301, 302). Only the prior on its own plan returned [196, 197) twice.
* On collection 5, question 2, both matched methods chose 1986 at the wrong position 25. **Both crossed alternatives** selected 1986 at the required 152, then 1996 at the same position in the edited record. This success lies outside the original 16. It illustrates why an answer recovered by a combination is insufficient to identify a winning policy.

## Uncertainty and decision

For these fixed contrasts, resample 34 whole collections 10,000 times at seed 910580. Positive means a gain from the named replacement. For the reader on the first two lines only the probability map changes. For the plan, the lift stays with the measured packet. Adjust 60 contrasts across two rates. This diagnostic uses a different comparison family from the strongest-rival test.

| Verified pairs, points | Gained · lost | Difference | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Replace reader on field plan | 7 · 14 | −2.662 | [−9.524, 3.153] | [−14.807, 6.781] |
| Replace reader on prior plan | 13 · 1 | +4.563 | [−0.375, 11.184] | [−1.503, 16.946] |
| Replace plan with field reader | 12 · 8 | +1.521 | [−5.240, 7.047] | [−12.279, 10.581] |
| Replace plan with prior reader | 28 · 5 | +8.745 | [1.688, 16.485] | [−2.616, 23.149] |
| Replace both | 16 · 0 | +6.084 | [1.646, 11.112] | [0, 14.968] |

Replacing the plan on the field reader improved paired year fidelity by 6.303 points [2.500, 10.594], simultaneously [0.070, 13.830], and increased state error by 2.703 points [1.657, 3.727]. The two effects work against each other. The improvement in the verified response rate from replacing that plan alone is uncertain.

No new fits. Each deployed version still occupies 768 B with its original component counts and [public assets](relation-price.json). Checks and isolated reads took 536.60 s. Reader calls totaled 139.96, 124.56, 134.02 and 123.92 s in table order. Peak RSS was 582,139,904 B for grading and 1,814,380,544 for the reader, with 1,218,426,716 B peak MLX allocation that may overlap RSS.

**Decision.** Test [explicit numeric fidelity](numbers.md) on development. Separately test whether the location error with correct years arises in the lift or at answer selection. A correction that simply assigns more observations to every year cannot by itself guarantee the right location.

[The third-factor test](counter-lift.md) now separates the lift from the measured plan. The correct year returned under hard reconstruction in collection 20. Both lifts failed on the five location errors in collection 33.
