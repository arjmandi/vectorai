# Does repairing the writer improve the answer?

**One more binding survived at 448 bytes.** Reversing the frozen contextual encoder more accurately repaired all 52 demonstrated exclusions from the writer's coarse regions. After the reader reconstructed the contextual vectors and projected them back into words, the field still lost five bindings that a simpler count model retained. At 512 bytes both writers preserved all bindings. The better inverse reduced the state error sharply there without changing any exact-window count.

[Writer and first choices](front.md) · [880 isolated reads](front-dev/) · [Totals](front-summary.csv) · [Source quartets](front-sources.csv) · [Intervals](front-comparisons.csv) · [Costs](front-costs.csv) · [Audit](front-audit.json)

## Full read from bytes

Five development excerpts, each original, both single changes and their combination. Each has 320 pieces and two contrast questions. Each of the 20 versions was written independently at each cap. The [runner](front_read.py) kept the signs, method policy and question head fixed between corresponding readers, allowing the two writers to produce different measurements. There were 2 writers × 2 caps × 11 methods × 20 records. The two strongest direct results for distinct outcomes can come from different methods.

| Bytes and writer | Field error | Best direct error | Field pieces / 6,400 | Best direct pieces | Field verified / 40 | Best direct verified | Exact 48 / 112 / 224 words, field and best direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| 448 original | 41.418% | 38.999% | 5,680 | 5,740 | 34 | 40 | 0 / 0 / 0 |
| 448 checked | 41.213% | 38.632% | 5,693 | 5,750 | 35 | 40 | 0 / 0 / 0 |
| 512 original | 8.242% | 8.242% | 6,340 | 6,340 | 40 | 40 | 32 / 32 / 20 |
| 512 checked | 4.815% | 4.579% | 6,352 | 6,356 | 40 | 40 | 32 / 32 / 20 |

The error is root squared distance relative to the centered target norm. At 448 B a single direct update had the lowest error and the most correct pieces. The count model preserved both supports across all five complete quartets. The field did so for three quartets. No method's neural question reader verified a single answer at either rate. The positive scores use the specialized binding rule.

On the [first checked record](front-dev/0-original-448.json) the field and the single update both rendered “not” as “never” at position 67. Both missed “rendition” at span [65, 66) and verified “song” at [48, 49). The direct count model verified both. The field got one more piece right in that excerpt than either direct competitor, 299 versus 298 of 320. Piece accuracy alone misses this distinction.

The checked field's state advantage against the best of ten direct methods was −2.581 points [−6.514, −0.547] at 448 B and −0.236 [−0.409, 0] at 512 B. Verified margins were −12.5 [−27.5, 0] and 0 [0, 0]. Within the field the checked writer reduced error by 0.205 points [0, 0.492] and 3.428 [0, 5.860]. The [analysis](front_report.py) uses 10,000 paired source draws, seed 719053, reselecting direct rivals in each draw. No positive lower bound survived 66 simultaneous comparisons. The 448 B checked state margin remained negative [−9.953, −0.377]. All limits describe five seen quartets.

For 20 checked records the 640 header bytes and 5,070 region bytes left 26,000 or 36,240 measurement bits. No padding. The field took 25.71 and 26.65 seconds to write, 18.03 and 18.47 seconds to read. A single update took 25.71 and 26.65 seconds to write, 14.88 and 15.98 seconds to read. The count model used 15.11 and 15.92 seconds to read. Peak worker RSS was 2,096,037,888 bytes and reported accelerator peak 1,185,742,860 bytes on shared memory. The common writer peaked at 1,171,079,168 bytes. No additional training.

## Where the recovered distinctions went

On checked 512 B records the field initially selected 6,384 correct pieces, then recovered 6,352 through the public contextual lift. One direct update went from 6,388 to 6,356. A [byte validity constraint](string.md) and a separate [projection check](state-results.md) isolate those two losses. With both fixes the field and one update each recover all 6,400 pieces. The [measurement coding trial](sign-code.md) asks how many of those same distinctions fit at 448 B. No registered comparison was changed.
