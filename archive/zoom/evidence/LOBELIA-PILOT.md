# Can we show a reader what changed while training it?

[Plan](../LOBELIA.md) · [Local attention experiment](../LOBELIA-FIT.md) · [Identity for the integrated change](../THEORY.md#1011-where-in-the-reader-did-a-change-of-meaning-act) · [Scoring rules](../LOBELIA-GRADE.md)

**At 48 words, 822 of 4,977 training pairs requiring different supported answers have identical token inputs.** The same independent reader cannot answer both correctly. At 112 words the count is 51. At 224 each of those pairs is distinguishable. These are counts of unordered pairs of versions, including overlapping pairs from one training question. They cannot be treated as counts of failed groups, decisions or test cases.

| Words | Eligible pairs | Change on just one side | Including unknown | Groups with at least one pair | Marked premise positions | Overlap after moving marks |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 4,155 | 159 | 897 | 1,191 | 125,498 | 44,695 |
| 112 | 4,926 | 124 | 1,049 | 1,344 | 139,576 | 7,878 |
| 224 | 4,977 | 135 | 1,061 | 1,352 | 90,486 | 1,783 |

For each eligible pair, mark the tokens outside a common alignment of the two visible premises. Treat those positions as the input to a second calculation of the final attention, while keeping the rest of the model unchanged. Compare the change in preference for the two correct answers over their exchange. The integral of the change in that preference equals the difference between the two endpoints. The training score rewards a positive difference. A control moves the marks as far out of the original set as a cyclic shift permits, retaining the exact number of marked subwords.

This tests a location inside a model. It does not identify a causal word in the original document. Marked spans include changes in which sentences were displayed. The control still shares 35.6% of marked positions at 48 words, versus 2.0% at 224. No marks or related versions enter the deployed reader.

## Verification before training

The [input audit](../results/lobelia_inputs.csv) recovered the original BLUEBELL excerpts for all three splits. The longest test input took 348 of 512 available positions. Length-specific padding and fixed-size batches are part of the serving rule.

Across 48 training inputs of 9 to 310 subwords, the MLX implementation reproduced every choice of [the reference English model](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/tree/6f5cf0a2b59cabb106aca4c287eed12e357e90eb) in float32 on CPU. The largest absolute logit difference was 0.00646. Repacking the final layer for five simultaneous views changed a logit by at most 0.00196 with the same keys visible. Six training updates covering all five objectives gave finite gradients. An independent run reproduced every update hash. This checks execution only. Held accuracy and any advantage over the direct readers remain unmeasured.

[Training incidence](../results/lobelia_marks.csv) · [CPU inventory](../results/lobelia_reference.csv) · [Model parity](../results/lobelia_pilot.csv) · [Six updates](../results/lobelia_steps.csv)
