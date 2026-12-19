# How many observations should protect a word?

**One existing sign was enough to change “rendition was never released” back to “rendition was not released”.** On the same record the writer that redirected exactly eight signs turned two occurrences of *and* into commas. The writer that chose its own allocation kept one of the two, at position 23. It still lost the one at 222. Both writers kept the same total length of 448 bytes.

[Earlier errors](scope-pilot.md) · [Fixed budgets](modifier-summary.csv) · [By source](modifier-stage.csv) · [Intervals](modifier-checks.csv) · [Actual phrases](modifier-examples.json) · [Paid packets and choices](modifier-fit.json)

## Fixed observations

Revisit the five [development excerpts](scope-data.md), with four versions of each excerpt, each 320 wordpieces. Keep the 20 reserved sources separate. Grade the first choices before the contextual lift. Both fragments must match in full, from the left anchor through the word after the adverb. The writer receives no prompts or supports.

The earlier polarity repair distinguished twelve markers from all other directions. The new [measurement rule](modifier_wire.py) gives each marker and each of eleven more adverbs a separate class. Group all others together. After a prefix of ordinary paid signs, keep the public alternatives consistent with those sign planes. For each unused plane and offset, sum the weights of cross-class pairs that it separates. Pick the maximum, then the largest margin to its nearest compatible value, then the earliest site, axis and offset index. Send the sign of the recovered continuous projection and repeat.

The first rule gives equal weight to all crossing pairs. The second weights a pair by the product of the two public smoothed frequencies normalized within the compatible set. Use one plus the floor of 4,096 times each share. The third multiplies by one plus the floor of 63 times the estimated probability that the preceding piece is an auxiliary. This probability uses its compatible alternatives and public counts. No local word identity, auxiliary flag or position is supplied as metadata. If the pairing rule runs out of eligible contrasts, the remaining sign slots must be zero. Their cost remains charged. The reader recomputes every decision.

| 448-byte allocation | Field, both fragments | Strongest direct | Field, all 6,400 | Best direct, all | Paired piece difference in points, 95% |
|---|---:|---:|---:|---:|---:|
| Original | 14/20 | 20/20 recurrence | 5,656 | 5,740 single | −1.313 [−2.438, −0.375] |
| Eight equal-weight signs | 18/20 | 20/20 recurrence | 5,641 | 5,717 single | −1.188 [−2.438, −0.281] |
| Eight frequency-weighted signs | 20/20 | 20/20 recurrence | 5,647 | 5,726 single | −1.234 [−2.484, −0.219] |
| Eight with auxiliary priority | 20/20 | 20/20 recurrence | 5,647 | 5,726 single | −1.234 [−2.484, −0.219] |
| Twenty-four with auxiliary priority | 20/20 | 20/20 recurrence | 5,605 | 5,670 single | −1.016 [−2.203, −0.109] |

Fewer remaining possible conflicts did not imply better fidelity. Equal weighting left only 48 conflicting pairs but missed *not* twice. Frequency weighting left 230 and got both fragments right in all versions. Its field corrected 39 pieces and spoiled 48, with 40 of 160 reserved signs unused. Twenty-four signs with auxiliary priority removed every counted conflict, left 340/480 signs unused and spoiled 107 pieces while fixing 56. At 512 bytes both sides recovered all fragments, with 6,340/6,400 pieces apiece except for the twenty-four-sign allocation, where both best scores fell to 6,338.

## Let the writer choose the price

[Writer](modifier_select.py) · [Per-method fits](modifier-select.json) · [Independent read](modifier_audit.py) · [Results](modifier-selected-summary.csv) · [Intervals](modifier-selected-checks.csv) · [Every change](modifier-changes.json) · [Examples](modifier-selected-examples.json)

At 448 bytes try 0, 1, 2, 4 and 8 frequency-weighted signs. Use the same input states, public inverse and menu for each method. For the target use the nearest public directions from the inverse. This estimate itself missed 56 of 6,400 pieces. Minimize class disagreements, then all disagreements, then number of redirected signs. The existing header pays for each method, style and count. The grader sees the true text only after selection and isolated reading.

| Result on 20 independently written versions | Field | Strongest direct | Paired difference | Simultaneous 95% |
|---|---:|---:|---:|---:|
| Both fragments | 20/20 | 20/20 | 0 [0, 0] | [0, 0] |
| All four versions | 5/5 | 5/5 | 0 [0, 0] | [0, 0] |
| Every piece | 5,683/6,400 | 5,754/6,400 single | −1.109 [−2.344, −0.281] | [−2.578, −0.125] |

**Selection recovered the aggregate loss and still spoiled individual words.** Against its own original allocation, the field fixed 37 and spoiled 10, a net gain of 27 pieces or 0.422 points [0.047, 0.906]. The direct single update fixed 21 and spoiled seven, gaining 0.219 points [0.094, 0.359]. The field moved 46 signs in total with none unused. The direct update reserved 43 and left three unused. On the second excerpt with exchanged adverbs both the fixed and selected field allocations kept “airports are also film-safe” and changed *can* to *or* at position 127. The zero allocation was selected on seven field records. Forcing every record to spend eight signs was wasteful.

The paired checks use 10,000 resamples of the five sources. Each comparison against direct readers reselects the leader per draw. The fixed, selected and within-method tables adjust for 40, four and six comparisons respectively. These are exploratory families on previously seen data. All 40 fixed and four selected simultaneous tests failed to favor the field. The experiment measures lexical binding and general word loss, without testing question answering or entailment.

## Costs

The [independent decoder](modifier_reader.py) reconstructed the exact sign choices from all 1,400 fixed-menu and 140 selected records. At 448 bytes each policy paid 640 header bytes, 5,078 region bytes and 25,936 sign bits across the 20 records. At 512 bytes the headers and region costs were unchanged, with 36,176 sign bits. No extra per-document charge was hidden outside the wire. The public dictionaries come from the reader vocabulary and the listed words in the code.

Fixed-menu writing and encoding took 35.69 seconds across settings with peak process RSS 1,063,288,832 bytes. Isolated reading including grading took 178.3 seconds across those settings. For selected records the full five-option field writer cost 35.14 seconds, direct single 30.72, including the same shared preprocessing in each. Selected field and single reads cost 2.90 and 1.97 seconds. Peak writer and reader RSS reached 965,722,112 and 798,638,080 bytes. The fixed reader peaked at 808,468,480 bytes. These times stop before a final contextual lift or answering. The remaining question is whether recurrence can exclude a wrong repeated word without relying on paid repairs at every affected site.
