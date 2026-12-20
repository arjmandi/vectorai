# Exact states still miss the chain

The field recovered **21 of 36 complete state matrices exactly** from 2,048 bytes each. On 20 of those 21 it still failed the original question. The strongest direct method on verified answers succeeded on precisely the same two originals and the same 21 of 78 explicit steps. No outcome passed its simultaneous test.

[Source limits](hop-data.md) · [Registered rules](hop-registered.md) · [Freeze](hop-lock.json) · [Audit](hop-held-fixed-audit.json) · [Every source](hop-held-fixed-sources.csv) · [All methods](hop-held-fixed-summary.csv) · [Paired uncertainty](hop-held-fixed-comparisons.csv) · [Receipts ending in -fixed](hop-held/)

## All 36 reserved MuSiQue-Ans items

Each document includes all 20 titles and paragraphs in supplied order. We verified all 576 records from the 16 physical arms. The selector takes a paid direct packet using state error alone. It chose one update on 34 documents, the stack on one and the phase reader on one. The field chose the unmodified peak at all 36 endpoints. A question arrives only after serialization. The structured questions additionally supply the unresolved decomposition. They use the reader's own earlier responses.

Gains in percentage points favor the field. The 10,000 paired draws resample 19 overlap components with seed 160377 and choose the best eligible rival anew per draw. Simultaneous limits cover 22 tests over two rates. **Zero of 11** passed at the fixed rate. The zero-width intervals record the ties on these observations. They provide no population equivalence guarantee.

| Primary outcome | Field | Strongest direct | Gain | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Centered state error | 5.8352% | 5.6832% selector | −0.1520 | [−0.4395, 0] | [−0.6567, 0] |
| Correct pieces / 49,566 | 49,455 | 49,459 phase | −0.0081 | [−0.0274, 0] | [−0.0430, 0] |
| Original questions / 36 | 2 | 2 single | 0 | [0, 0] | [0, 0] |
| Verified steps / 78 | 21 | 21 single | 0 | [0, 0] | [0, 0] |
| Complete chains / 36 | 5 | 5 single | 0 | [0, 0] | [0, 0] |
| All answer neighborhoods / 36 | 33 | 33 single | 0 | [0, 0] | [0, 0] |
| All supporting paragraphs / 36 | 29 | 29 single | 0 | [0, 0] | [0, 0] |
| Exact nested step views at 48 words / 78 | 19 | 19 single | 0 | [0, 0] | [0, 0] |
| At 112 words / 78 | 15 | 15 single | 0 | [0, 0] | [0, 0] |
| At 224 words / 78 | 14 | 14 single | 0 | [0, 0] | [0, 0] |
| Mean nested step rate | 20.513% | 20.513% single | 0 | [0, 0] | [0, 0] |

The single update alone reached 5.7815% centered error and recovered 49,457 pieces. The best generic state control, the neural codec, had 84.5678% centered error and zero verified steps. The direct message controls receive the same lexical information and opportunity to select an endpoint as the field.

## Where recovery fails

The full-state and raw-word references each verified 2 originals, 22 steps and 5 chains. The full-state projection changed 15 pieces and left 26 documents completely spelled as supplied. The field left 15 entirely intact. This distinction matters because a perfect state can still yield a wrong word. All 78 steps have at least one valid support span.

| Disjoint failure category | Original questions | Explicit steps |
|---|---:|---:|
| Every piece of the document correct | 14 | 23 |
| Required paragraph exact, other text damaged | 19 | 27 |
| Required neighborhood exact, paragraph damaged | 1 | 4 |
| No intact answer neighborhood | 0 | 3 |
| Total failures | 34 | 57 |

The [failure partition](hop-held-fixed-partition.csv) also records 34 of 57 missed steps with zero state error. Of 31 incomplete chains, 13 had all pieces exact, another 11 had all supporting paragraphs exact and another four had every answer neighborhood. Three had a broken neighborhood. The [event audit](hop-held-fixed-events.csv) finds zero field-exclusive answers or steps. Twenty-five of the 29 steps with a failed parent failed too. This association alone cannot identify how often an earlier error actually propagated.

* On item 276, the question asks when the Taifa of Francisco Giner de los Ríos' birthplace ceased to exist. With all 1,326 pieces and all states exact the original response was **1915** instead of **1065**. The first step gave **Ronda, Spain** instead of the annotated **Ronda**. The second returned **1065**, even with that longer place name. An exact chain therefore failed despite a correct final step.
* On item 2177 the Shakespeare Bridge question got **California** at [337, 338). One of the surrounding pieces required as evidence was damaged. This is the only lost verified step relative to the raw wording. The other missing neighborhoods, on items 976 and 1500, already failed on the source. See [parallel responses](hop-held-fixed-failures.json).

The [history intervention](hop-cascade.md) substitutes previous correct answers on the grading side. One step recovered and two regressed. The first verification failure cannot move under this intervention. The lower-rate protocol remains fixed.

## Resources

[Component costs](hop-held-fixed-costs.csv) · [Shared assets](relation-price.json) · [Preparation and training](hop-registered.md)

The 36 field packets use 73,728 bytes against 208,592 bytes of UTF-8. Headers take 1,152 bytes, regions 34,893 and signs 301,464 bits. There is no padding. Shared reader files total 550,912,384 bytes and the union with writer assets totals 560,743,048 bytes. Peak writer and isolated reader RSS were 1,709,080,576 and 1,487,486,976 bytes. The common encoder took 7.95 seconds. Field writing took 249.70 seconds and reading 299.37, including 104.91 for evolution, 69.52 for piece projection and 124.94 for questions. One update took 169.27 to write and 211.26 to read. Selection with shared setup took 490.45 to write and 214.44 to read. Independent direct writes summed to 1,917.30. These are aggregate timings on a shared machine with an [interruption](restart.md).

## One wrong piece in each missing neighborhood

[All seven isolated replays](hop-held-fixed-witness.json) · [Grader](hop_witness.py) · [Development check](hop-dev-fixed-witness.json)

For each of the three steps with no intact answer neighborhood under the field, replay every distinct packet from the field, the single update and the selector. The selector used the single update twice and the phase reader once. Only the original record and question strings entered each read. Every saved answer, interval, support flag, nested view, first-choice count and number of projection changes reproduced. The grader then located every defect in every admissible occurrence.

| Item, step | Required → reconstructed | Position | Measured signs | Compatible directions | Returned words |
|---|---|---:|---:|---:|---|
| 976, 1 | She → He | 631 | 1 | 33 | ACM and the IEEE |
| 1500, 2 | colon → full stop | 133 | 0 | 50 | CBS, and NBC |
| 2177, 1 | section → month | 332 | 3 | 2 | California |

Every intervening piece outside the listed substitution was correct within the respective required windows [629, 643), [128, 145) and [329, 346). The three choices were wrong **before** the contextual lift and the word projection retained all three. Each true direction and its selected replacement belonged to the same paid region and passed every measured sign. All the compared packets gave the same local defects and answers. All three neighborhoods were intact with uncompressed states.

The “California” step isolates a failure of evidence. At [337, 338) the location and answer were correct, but **month** replaced **section** five positions earlier. For this occurrence at least one further binary observation is necessary to distinguish those two hypotheses using only local sign compatibility. One distinguishing bit would suffice if both parties already share its test and the writer's continuous estimate lies on the right side. This conditional observation gives no extra bit to the method, no guarantee about the actual estimate and no lower bound for a reader using other positions. In particular a contextual prior could resolve the ambiguity without another measurement.

Full replay took 81.20 seconds. Peak RSS reached 789,233,664 bytes for the host and 1,592,819,712 for the isolated process. This diagnostic reuses the 2,048-byte records. The new evidence rules out a purely final-projection explanation for these three losses. It does not show that changing the support pieces would fix the two already wrong longer responses.
