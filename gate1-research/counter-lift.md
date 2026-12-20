# When the most probable year survives the lift

**The field plan plus the direct prior chose 1929 correctly and still lost it during reconstruction.** Taking the single most probable direction recovered the year at the final output and restored its answer. The same change did nothing for five other losses where the correct year was already available. These are exploratory interventions on the [completed 768-byte date study](counter-held-768.md).

[Registered outcomes](counter-held-768-audit.json) · [Initial choices](counter-angles.md) · [Four original combinations](counter-cross.md) · [Complementary reads](counter-held-lift/) · [All eight combinations](counter-held-768-lift-summary.csv) · [Site decisions](counter-held-768-lift-dates.csv) · [Questions](counter-held-768-lift-questions.csv) · [Gains and losses](counter-held-768-lift-transitions.csv) · [Paired uncertainty](counter-held-768-lift-limits.csv)

## Separate measurements, probabilities and reconstruction

Both original writers paid for an ordered region sequence and a sequence of binary measurements. Each chose a measurement schedule and a lift. The original crossed comparison changed the probability law or changed the plan including its selected lift. To remove the latter ambiguity, test every combination at the two already chosen schedules. The **hard** lift sends the most likely public direction through the contextual encoder. The **soft** lift sends its posterior mean. Both apply the same final word projection and question head.

For each of 34 pairs, 2 versions, 2 plans and 2 probability laws, [flip only the lift](counter_lift.py) in a 768-byte record and perform another isolated read. Preserve the region and measurement body, recheck checksums and verify that the count of correct initial choices and every first decision's correctness on edited sites are unchanged. Compare each state error to the original fitted candidate. The [aggregator](counter_lift_report.py) joins the 272 new and 272 existing reads. No new fitting or use of the grader for selection. A fixed lift can differ from the independently chosen one in the original comparison.

| Measurement plan | Probability law | Lift | Centered error | Correct pieces / 34,308 | Both edits / 238 | Both targets / 124 | Answer pairs / 263 | Exact 224-word pairs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Field | Field | Hard | 16.148% | 33,689 | 222 | 113 | 137 | 75 |
| Field | Field | Soft | 15.653% | 33,682 | 222 | 113 | 137 | 70 |
| Field | Prior | Hard | 24.697% | 32,969 | 219 | 113 | 132 | 54 |
| Field | Prior | Soft | 23.921% | 32,975 | 219 | 112 | 129 | 54 |
| Prior | Field | Hard | 18.910% | 33,525 | 236 | 123 | 140 | 75 |
| Prior | Field | Soft | 18.086% | 33,539 | 237 | 123 | 140 | 71 |
| Prior | Prior | Hard | 21.389% | 33,330 | 237 | 124 | 152 | 80 |
| Prior | Prior | Soft | 21.249% | 33,324 | 237 | 124 | 152 | 80 |

Use 10,000 paired draws of whole collections at seed 726508. These are fixed-factor differences, with 144 simultaneous tests for two budgets, twelve edges of the cube and six outcomes. The original [direct competition](counter-held-768-comparisons.csv) with rival reselection remains the decision test.

* With the field plan and probability law, switching from hard to soft reduced state error by 0.495 points, paired [0.013, 1.112] and simultaneous [−0.262, 1.697]. Answers gained five and lost five. The net 0 points had paired limits [−5.475, 4.626] and simultaneous limits [−9.991, 8.693].
* With the field plan and direct prior, soft reduced error by 0.776 points, simultaneous [0.174, 1.371]. It gained two and lost two edited positions and lost three answer pairs without a gain, −1.141 points, paired [−3.113, 0] and simultaneous [−5.546, 0].
* With the prior plan, the soft field improved state error by 0.824 points, simultaneous [0.254, 1.298]. It recovered one extra changed site with no change to any paired answer. With the prior on both sides, the lift changed neither paired answers nor edited-site recovery.

## Two different failure mechanisms

**Collection 20, site 391.** The field measurements left three compatible directions. The prior picked 1928 and 1929, while the field probability law missed both. Under the prior, both lifts retained the first year's answer at [391, 392). After the edit the soft lift failed the final piece and the head picked [388, 392). Hard recovered the year and [391, 392), verifying question 6 in both versions. See the [original](counter-held-cross/20-768.json) and [complementary](counter-held-lift/20-768.json) traces. It is possible to repair this case at fixed bytes without changing the prior or buying an additional sign.

**Collection 33, site 196.** All eight versions jointly recovered the year. For questions 2 through 6, both probability laws on the field plan still picked [265, 268) twice, regardless of lift. Changing the plan for the field moved the first response to the correct [196, 197) and the second to [301, 302). The direct prior on its own plan selected the correct interval on both versions with either lift. See the [original](counter-held-cross/33-768.json) and [complementary](counter-held-lift/33-768.json) traces. The five questions share this failure. They are not independent replications.

The complementary run took 493.06 s, with 589,037,568 bytes peak grader RSS. The largest reader RSS over the combined data was 2,159,738,880 bytes. MLX peaked at 1,220,540,252 bytes and can overlap RSS. [Public assets](relation-price.json) and [original component costs](counter-held-768-costs.csv) are unchanged. The lift and method are in the paid header. The smaller error of a mean direction gives no guarantee that a word or location survives.
