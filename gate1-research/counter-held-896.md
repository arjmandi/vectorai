# At 896 bytes the dates survive. The reader still misses 112 pairs.

**The field and every direct lexical method recovered all 34,308 first choices, all final pieces and the contextual target with zero measured squared error.** All gave the same full question traces as the uncompressed reader. Each verified both versions for 151 of 263 questions. That puts a precise limit on what this reader can gain by repairing the representation alone at this rate. Gate 1 remains open.

[Protocol](counter-registered.md) · [Frozen dependencies](counter-lock.json) · [Audit](counter-held-896-audit.json) · [Original receipts](counter-held/) · [Methods](counter-held-896-summary.csv) · [Sources](counter-held-896-pairs.csv) · [Uncertainty](counter-held-896-comparisons.csv)

## What failed when every date survived?

In [collection 0](counter-held/00-896.json), two questions use the same wording, “when was the minimum wage established in the united states”. They ask for two different positions. The first target at [85,86) changes from 1938 to 2017. The second at [244,245) changes from 1912 to 1910. The dates follow the two supplied versions, including their counterfactual changes. The field, the direct prior and the raw-state reader all answered 1912 and 1910 at the second site. That passes the second pair and fails the first.

The [graded failures](counter-held-896-failures.json) include this example. For a fixed record and identical prompt, the deterministic per-question head must give one answer with one location. There are at least [11 impossible paired answers](counter-prompt-ceiling.json) over the panel. Of the 112 failures, 101 exceed that guaranteed minimum. They are not proved impossible for a different reader. In every failure both versions already have exact wording and states, so further state recovery alone cannot change any of those decisions.

## All seven comparisons

All 34 held collections, both independently encoded versions, every question and every measured site stayed in the sample. In each of 10,000 paired draws the complete source group stays together and the best eligible rival is selected again. Simultaneous checks cover all fourteen outcomes at the two registered rates. Positive gain favors the field, including for error reduction.

| Outcome | Field | Strongest direct | Paired and simultaneous 95% limits in points |
|---|---:|---:|---:|
| Centered state error | 0% | 0% | [0, 0] |
| Verified in both versions | 151/263 | 151/263 | [0, 0] |
| Changed positions in both versions | 238/238 | 238/238 | [0, 0] |
| Exact 48-word view with verified pair | 151/263 | 151/263 | [0, 0] |
| Exact 112-word view with verified pair | 151/263 | 151/263 | [0, 0] |
| Exact 224-word view with verified pair | 151/263 | 151/263 | [0, 0] |
| Mean zoom | 57.414% | 57.414% | [0, 0] |

These degenerate intervals reflect identical performance on the observed sources. They say nothing about equivalence outside this sample. The five generic direct controls stayed in the competition, with the neural baseline at 84.767% centered error and zero verified pairs. The local frequency prior alone reached every entry in the best-direct column. The direct selector chose it on all 68 records. There are **zero positive primary comparisons out of seven**, or zero out of fourteen including [768 bytes](counter-held-768.md).

## Was this the same record?

The [byte audit](counter-held-896-identity.csv) verified all 1,020 lexical packets separately from the five generic controls. Removing only the method identifier and refreshing the checksum made the prior and the field records byte-identical on 62 of 68 versions. The other six used different measurements. All 15 lexical methods selected hard lifts on every record. For 58 versions under the field and 56 under the prior, *all four* hard schedules had both zero estimated mismatches and zero state loss. The [counts by method](counter-held-896-identity.json) include the first choice, final wording, state, complete trace, selected lift and equality of packet bodies. At [768 bytes](counter-held-768-identity.csv), only 24 of 68 records had the same canonical bytes and the field had only 38 exact versions. These are two different mechanisms of a tie. Some records select the same observations and others recover the same states despite different observations.

## The paired change in rate

When the cap rose by 128 bytes, the field retained 136 paired answers and gained 15. It lost none. The gain is 5.703 points with paired 95% limits [1.288, 11.328]. All 16 missing edited positions were recovered. The prior retained 149 answers, gained two and lost three. The strongest observed direct score moved from 152 to 151, a change of −0.380 points [−4.029, 1.581]. Greater fidelity can remove a correct answer that happened because of an earlier error. The field's deficit closed to a tie. The [transitions](counter-change.csv) and [paired estimates](counter-change.json) are exploratory follow-ups to the full registered comparison.

## Price

Each method uses 60,928 bytes over the 68 records. The field and prior each spend 2,176 bytes on headers, 27,482 on ordered regions and 250,160 bits on measurements, with zero padding. Source UTF-8 totals 160,814 bytes. The target uses three frozen contextual blocks from the [shared encoder and calibration assets](counter-registered.md). The reader gets the paid observations, shared models and a fresh question. It has no access to the source or answer locations.

[Measured costs](counter-held-896-costs.csv) across all versions include 5.11 s of encoding. The field fit took 214.13 s and the prior 181.15 s. Internal reads took 125.08 s and 130.51 s respectively, with 24.71 s versus 19.01 s for state restoration. Wall reads took 125.33 s and 130.88 s. Peak writer RSS was 2,176,122,880 bytes. Reader peak RSS was 2,163,818,496 bytes for both. The field reader's accelerator high-water mark was 1,222,571,868 bytes, the prior's 1,220,540,252 bytes. Do not add these shared-memory measures together. The host was under severe [storage pressure](restart.md), with concurrent workloads and restarts. These measurements do not support a latency claim.

**Decision.** At the higher rate the elementary direct method already reconstructs the target perfectly. A useful test of dynamics needs a lower rate, variation in evidence and a readout that can recognize the recovered distinction. The [separate development experiment](zones.md) changes the measurement schedule with an equally informed direct competitor. It must not be tuned against these held pairs.

## Does the measuring rule matter even at the exact rate?

The [first-choice crossing](counter-held-896-angle-summary.json) forced each reader to use the other writer's plan on all 68 records. Both directions still reconstructed the 238 edited positions in pairs, including all 124 targets. Across both versions 475 of 476 edited positions had just one sign-compatible direction under either writer, including all 248 target instances. The counts come from the [per-site table](counter-held-896-angles.csv) and [grouped comparison](counter-held-896-angle-effects.csv).

On all 34,308 positions a difference is measurable. The field moved from 34,308 correct on its own plan to 34,306 on the prior's plan. The prior moved from 34,308 to 34,304 on the field's. The two and four missed pieces are outside the edited sites. The [four-way table](counter-held-896-angle-rows.csv) is a first-choice diagnosis only. A different first decision need not imply different wording or a different answer. The calculation took 50.98 seconds and peak RSS was 801,882,112 bytes. Only the original independent reads enter the table of primary results.
