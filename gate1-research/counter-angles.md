# Which years did the measurements distinguish?

**At 768 bytes, switching to the direct prior’s measurement plan recovers 14 additional edited sites with the field reader held fixed.** It also loses 164 correct first choices elsewhere on balance. The field’s original writer minimized an aggregate loss that allowed this trade. This is a diagnostic on [34 already scored pairs](counter-held-768.md). The first choice is the most probable public direction before the lift back to contextual states, lexical projection and answer head.

[Checked plans and methods](counter_angles.py) · [Site predictions](counter-held-768-angles.csv) · [Every read](counter-held-768-angle-rows.csv) · [Totals](counter-held-768-angle-summary.json) · [Groups](counter-held-768-angle-groups.json) · [Limits](counter-held-768-angle-effects.csv) · [Recompute](counter_angle_effect.py)

## Cross the measured choices

The paid packet fixes the ordered regions, the thresholds and every sign. Each law sees the same decoded evidence when applied to a given packet. Use both independently fitted packets. Removing the reader tag gives identical inputs on 24 of 68 records. Reproduce the original count of first choices and every edited-site correctness flag on each registered diagonal. No fitting and no questions enter this step.

| Plan | Reader | Signs on edits / 180,528 | Initial pieces / 34,308 | Both edits / 238 | Both targets / 124 |
|---|---|---:|---:|---:|---:|
| Field | Field | 2,840 | 33,689 | 222 | 113 |
| Field | Prior | 2,840 | 32,969 | 219 | 113 |
| Prior | Field | 2,907 | 33,525 | 236 | 123 |
| Prior | Prior | 2,907 | 33,330 | 237 | 124 |

Sign counts pool both versions of 238 edited sites. The field regained 16 edited sites and lost two others, collection 22 site 286 and collection 29 site 261. The prior gained 19 and lost one. Only 67 signs move to the edited sites on net and 49 of those go to the 124 targeted changes. This difference is a retrospective count, without any paid list of edits. Changing plan may also change the entire measurement sequence and thresholds. The data cannot attribute the gain to those 67 bits alone. For instance, on source 26 the changed suffix receives six signs under both plans and only one plan supports the right field prediction.

Recompute uncertainty on 10,000 paired resamples of the 34 whole collections, seed 755278. Entries below are the effect of replacing the field plan with the prior plan, keeping the named reader. Bonferroni limits cover nine measurements at both caps. These descriptive comparisons hold the two laws fixed.

| Change | Points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|
| Unique nominal match to the true edited direction | +8.403 | [3.540, 14.024] | [1.936, 17.579] |
| Both edited pieces, field | +5.882 | [2.101, 10.170] | [0.431, 12.500] |
| Both edited pieces, prior | +7.563 | [3.279, 12.605] | [1.326, 15.130] |
| All positions, field | −0.478 | [−0.847, −0.156] | [−1.048, −0.026] |
| All positions, prior | +1.052 | [0.527, 1.690] | [0.344, 2.084] |

## Three different mechanisms

A nominal match means the public direction lies in the paid region and agrees with every measured sign. The writer projects a continuous inverse estimate, so the true public direction can disagree with an actual sign. Uniqueness under that nominal model does not force the true piece. It also does not constrain the later lexical head.

* **No measurement.** At collection 22, site 303, the field plan left 49 directions with no signs in both orders. The field chose “October” both times instead of 2018 and 2017. The local prior chose 2007 both times. The other plan paid seven signs in each version and isolated both years. Both readers then succeeded.
* **Multiple compatible years.** At collection 20, site 391, four signs left three directions in each version. The local prior still chose 1928 and 1929. Evolution reduced their mass from 0.334 and 0.336 to 0.085 and 0.109 and chose 1930 and 1880. Six signs before and five after under the other plan left one correct direction each, recovered by either reader.
* **A unique match overruled.** At collection 26, site 12, suffix “75” was the only compatible direction after the change. The field assigned it 0.165 and chose “76”. The local prior assigned “75” probability 0.947. The different measured planes under the prior plan made the field choose “75” with probability 0.999.

On the 476 individual edited positions, the field plan gave 432 unique correct matches. The field missed two of them and the prior missed none. Forty had several compatible directions and at least one sign. The field recovered 26 and the prior 23, with 17 in common. Three more were unmeasured, and one true direction contradicted the signs despite a unique *wrong* match. Both readers failed on all four. Under the other plan 472 matches were uniquely correct and both readers got all 472. Four positions were ambiguous. Neither plan establishes that the equation must lose on all such problems.

**Next decision.** Cross the four complete isolated reads per version. Count both recoveries and new regressions after the final answer head. For a development test, weight all number-like public directions when selecting a measurement plan, using the embedding-derived inverse alone. Never provide the locations of the dates to the writer. Compare the same choice for every direct program. The diagnostic took 40.94 s with peak RSS 800,178,176 B, excluding the registered fits and answer stages.

## Isolated pilot of the crossed experiment

[Implementation](counter_cross.py) · [Grading](counter_cross_report.py) · [Eight development reads](counter-dev-cross/00-768.json) · [Totals](counter-dev-768-cross-summary.csv) · [By question](counter-dev-768-cross-questions.csv)

On the original development pair, retain both independently chosen measurement plans and the lift associated with each. Recompute the method code and checksum only, check equality of the remaining body, and run every combination through the isolated contextual reader. Verify the four state errors in each version against the fitted menu and the deployed diagonals against the original question traces before aggregation.

At 768 B each all four combinations verified 6/7 answer pairs. Both deployed methods recovered all eight exchanged sites and five 48-word pairs. Changing just the reader on the field plan gave zero 48-word pairs. Changing just the plan on the field reader gave three and lost one edited site, outside the four target sites. The matched field, matched prior, field plan with prior reader and prior plan with field reader respectively had centered errors 12.527%, 13.845%, 14.920% and 13.091%. Counts can tie on answers while the available detail differs. Eight reads and verification took 24.59 s. Peak RSS was 518,717,440 bytes at the grader and 1,923,923,968 at the reader. A single seen pair has no source interval.

The [complete crossed read](counter-cross.md) is available for all 34 scored pairs. It includes the eight regressions from replacing the plan while keeping the field.
