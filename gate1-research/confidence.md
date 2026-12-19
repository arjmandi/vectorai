# Does confidence predict what an answer needs?

**Exploratory follow-up.** Changing the fit criterion repaired [the passing-yards example](turn.md). On all 20 previously seen development passages, optimizing state error alone changed just that one field record. The field moved from 42/206 verified answers to 44. Its strongest direct competitor with the same objective also got 44. No evidence of a general repair follows from that case.

[All settings](confidence-development.csv) · [Paired limits](confidence-comparisons.csv) · [Per-source receipts](confidence-dev/) · [Study totals](confidence-summary.json) · [Replay](REPLAY.md#recurrence-study)

Each record retains 13 bits per position, rounded up to whole bytes, plus 32 header bytes. Total cost for one policy across all passages is 9,506 B. Use the same six eligible geometries and lifts per reader as in the [registered test](turn-registered.md). Score 480 candidates from contextual inputs without questions. The [writer](confidence_panel.py) freezes all choices, then sends each distinct selected packet for that reader to the isolated worker. This required 109 reads. Objectives choosing the same candidate share the resulting score in this analysis. No speed claim. The combined per-document loops took 170.8 s.

Let the reference direction be the public inverse of the input states, the distribution be the one inside each candidate, and the base loss be centered relative squared state error. Add one of six penalties. The original counts the fraction of winner disagreements. State alone adds zero. Log adds mean negative log mass of the reference. Maximum takes its worst site. These two floor the probability at $10^{-12}$. Linear adds mean missing probability. Brier adds the average squared distance between the distribution and the reference one-hot vector.

| Field objective | State error | Verified | Kept of 44 full-state successes | New | Raw 48 / 112 / 224 |
|---|---:|---:|---:|---:|---:|
| Original | 7.350% | 42 | 41 | 1 | 28 / 22 / 1 |
| State alone | 7.250% | 44 | 42 | 2 | 28 / 22 / 1 |
| Log | 7.494% | 44 | 42 | 2 | 27 / 21 / 1 |
| Maximum | 7.822% | 46 | 42 | 4 | 25 / 21 / 1 |
| Linear or Brier | 7.591% | 42 | 41 | 1 | 27 / 21 / 1 |

The six-update direct model matched every recorded field question outcome under each objective, including span coordinates and nested view indicators. Maximum achieved the best total for both at 46/206. Its gain over the best direct total was 0 points [0, 0]. It still lost two full-state answers on [passage 14](confidence-dev/14.json). One packet replaced Sanchez with Ramos. Another proposed Jung. State-only reconstruction had a 0.0076-point advantage over the best direct error of 7.257%, with a paired interval [−0.962, +0.017]. Maximum paid 0.564 points of additional error against that same best direct result, and lost three 48-word windows compared with the best direct view count.

[The analysis](confidence_report.py) uses 10,000 paired draws of 16 source groups. Direct selection repeats within draws and includes the independent, one-update and six-update policies across all six objectives, with a second comparison restricted to the same objective. The CSV includes simultaneous checks across 126 exploratory contrasts and comparisons with the original field. None is a fresh test. The next distinction is whether the correct public direction is absent, badly measured, or simply outvoted by implausible alternatives at a rare name.

## The name was present and the sign was wrong

[Per-plane audit](confidence-names.json) · [Reconstruction check](confidence_names.py)

In the 387-byte record the correct name was Mark Sanchez at positions 68 and 69, zero-based. The region at 69 contained the true direction among 49 possibilities and occurred just once. The repeated-region field receives no edges there. For any received signs its posterior is exactly the local posterior. A new coupling must reach outside that region to help.

The selected unrotated signs included plane 19. Its continuous input was +0.00316 but the shared response for Sanchez was −0.16992. All five signs agreed with both Ramos and Chong. Sanchez ranked fourth at 5.20%. The selected rotated record instead had a disagreement on plane 2, with true signed margin −0.10254. Jung and Getty passed all five tests. Sanchez ranked third at 6.93%. These rankings were unchanged by recurrence. The discarded rotation at scheduling gain 12 did choose Sanchez, but it made five errors elsewhere. The audit regenerates every selected baseline packet for this document and checks its SHA-256. Two extra reblends in the file preserve an early check using an already blended vector. Only the rows labeled `direct` sweep the weight of the original correction.

Increasing the soft correction from 35% to 70% retains 30% of the continuous inverse. With rotation and scheduling gain 12, all 218 preliminary directions became correct at the same rate. The same change alone leaves the unrotated direction ambiguous with Sultan. Test whether fitting all six choices again actually recovers the answer and how that change affects other passages.

## Correction fixes the name for both

[All outcomes](blend-development.csv) · [Per-source receipts](blend-dev/) · [Within setting](blend-comparisons.csv) · [Paired changes](blend-change.csv) · [Totals](blend-summary.json) · [Writer](confidence_blend.py)

Retain the original objective and change just the continuous mixture weight from 0.35 to 0.70. Each reader again fits all six candidates. The mixture is fixed across all records in each experiment and requires no new document flag. The 20 records total 9,506 B as before.

| At 70% correction | Centered error | Correct positions of 5,451 | Verified of 206 | Full-state successes kept of 44 | Raw 48 / 112 / 224 |
|---|---:|---:|---:|---:|---:|
| Independent | 3.405% | 5,445 | 43 | 43 | 37 / 30 / 6 |
| One update | 2.857% | 5,448 | 44 | 44 | 43 / 43 / 6 |
| Six updates | 2.857% | 5,448 | 44 | 44 | 43 / 43 / 6 |
| Field | 2.857% | 5,448 | 44 | 44 | 43 / 43 / 6 |

On [passage 14](blend-dev/14.json) all four chose the hard lift at rotation one and scheduling gain 12. All 218 positions and the entire state matrix were exact. Both questions about Mark Sanchez were restored, retaining all three original successes out of 18. On [passage 0](blend-dev/00.json), “an” at position 23 became “of”, preventing exact 48- and 112-word views around a correct answer at positions 1 and 2. On [passage 5](blend-dev/05.json) the field replaced “Bay” with “Dad” and “q” with “gh”. The other 18 records have zero state error.

Against the original field the reduction in centered error was **4.493 points** [2.205, 7.588]. The gain in verified answers was 0.971 points [0, 3.571]. Against the best revised direct result the differences were 0 [−1.211, 0] and 0 [0, 0]. Allowing all 36 direct options from both experiments, the best answer total remains the earlier 46. The revised field then loses 0.971 points [−4.301, 0]. Which full-state answers survive matters.

The [paired update analysis](confidence_change.py) uses 10,000 draws over the same 16 groups, reselects competitors in each draw and includes simultaneous limits over 21 contrasts. These exploratory limits do not adjust for the process of developing the change. The new panel took 260.3 s including all 480 fits and 126 reads. Stronger input correction is useful in this domain. Every observed gain at the original objective was available to a single direct update. Test the changed input on separate material with denser names.
