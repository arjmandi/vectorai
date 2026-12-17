# Which words does a reader need to keep?

[Question fixed in advance](../ROWAN.md) · [Derivative](../THEORY.md#863-the-influence-of-context-through-the-rest-of-the-model) · [Reader](../src/rowan_field.py) · [Checks of the contrast](../experiments/rowan_report.py)

**A derivative through the whole model helped select context. A window around a known answer was stronger at half length.** Among 2,048 passage and question pairs, the influence mixture reproduced the full reader's choice 1,639 times, compared with 1,505 for the matched attention mixture and 1,709 for the window. All three diagnostics used a complete neural read before deleting anything. They measure which information is useful for choosing words. They save no work on a new question.

## What changes if we remove a word?

The reader predicts where an answer starts and ends. It may keep those positions and still change its mind. Suppose a second date or a negation appears nearby. Removing it changes the context even if the answer remains available. That distinction makes it possible to measure the damage to context independently of losing a possible answer.

At each of the twelve layers, add a small value to all attention logits that use a given word as a key. Reverse differentiation gives the change of a smooth answer score with respect to **all** those values. This includes effects through the later layers. Take the magnitude of the signed changes under a common disturbance and under independent disturbances. Normalize across the passage. The [mathematical definition](../ROWAN.md#1-science) gives the exact units. The derivative is of a differentiable proxy. A winner-take-all choice of endpoints would have zero derivative almost everywhere.

We used 1,024 questions from 48 tuning articles. Each question was paired with its annotated passage and the highest-ranked different passage. Keep a fixed fraction of the original passage wordpieces rounded up. Keep all the question and special positions. No renumbering. We tested the full teacher on the surviving rows, permitting complete answers of up to 30 **original** positions. Score one when both original endpoints are reproduced. Reproducing the teacher can reproduce an error. A rival passage can have no correct answer at all.

## Seven ways to keep the same amount of context

The combined rules use 55% endpoint probabilities and 45% of the indicated context score. The window uses distance from the midpoint of the full teacher's predicted endpoints. The attention control uses mean received attention on the original passage.

| Kept by | Quarter | Half | Three quarters | Lost an endpoint at half | Kept both but answer changed at half |
|---|---:|---:|---:|---:|---:|
| Random | 108 | 360 | 862 | 1,414 | 274 |
| Window around the teacher's answer | **1,636** | **1,709** | 1,798 | 1 | 338 |
| Endpoint probabilities | 1,267 | 1,545 | 1,763 | 0 | 503 |
| Attention | 1,151 | 1,451 | 1,725 | 110 | 487 |
| Influence derivative | 1,398 | 1,651 | **1,835** | 17 | 380 |
| Endpoints and attention | 1,197 | 1,505 | 1,746 | 0 | 543 |
| Endpoints and influence | 1,386 | 1,639 | 1,830 | 0 | 409 |

**The specified half-length comparison passed.** Replacing attention with influence in the mixture added 134 agreements or **6.54 percentage points** [4.47, 8.76]. Both combinations preserved the winning positions in every case. The entire advantage came from how much of the surrounding context they retained. With only 162,337 of 323,696 passage wordpieces left, the mixture also reduced mean absolute change of the answer score measured on the entire original output support from 1.626 to 1.102.

On the annotated passages the difference was +5.76 points [3.99, 7.76]. On rivals it was +7.32 [3.94, 10.91]. The combined derivative lost to the window by 3.42 points [−5.00, −1.76] overall, with +1.27 on the annotated passages and −8.11 on rivals. All use 10,000 paired article resamples. Only the half-length comparison between the mixtures was primary. [Counts by passage type](../results/rowan_agreement.csv) · [Paired uncertainty](../results/rowan_differences.csv)

## How far does a local derivative extrapolate?

Gradually lower the attention log weights of the half to be removed, keeping all output positions. Compare the signed first-order prediction to the actual change of the smooth answer score. In each row the choice of words comes from the same endpoint and influence mixture. A prediction of no change gives the final column.

| Reduction in log weight | Correlation | Mean absolute prediction error | Root mean square error | Error predicting no change |
|---:|---:|---:|---:|---:|
| 0.02 | 0.99993 | 0.000073 | 0.000105 | 0.00864 |
| 0.5 | 0.96139 | 0.03985 | 0.05869 | 0.19762 |
| 8 | 0.40007 | 2.14250 | 3.12428 | 1.43505 |

Near the starting point the derivative worked. At 8 log units it did worse than predicting zero. This is a reason to consider measuring again after some change. It places no requirement on a cheaper prediction to reproduce the **size** of a deletion effect in order to order the words well. [Calibration across all seven methods](../results/rowan_calibration.csv)

## Arithmetic and physical deletion

The [CPU](../results/rowan_audit_cpu.csv) and [GPU](../results/rowan_audit_gpu.csv) tests used 8 and 32 pilot pairs. In single precision, ordinary logits and the differentiated implementation differed by at most $1.82\times 10^{-5}$. Centered directional differences at step 0.02 differed from the derivative by at most 0.000406. The largest common-shift derivative was below $1.32\times10^{-6}$. The single-precision main comparison physically removed rows and separately silenced the same keys while keeping the rows present. These computations should agree on retained logits in exact arithmetic. The largest discrepancy was 0.000094 or less. Of **43,008** answer comparisons, one choice differed, in the influence-only quarter-length run. We used the physically shortened computation to grade.

The half-precision pilot gave a largest ordinary-logit difference of 0.03125 and a largest directional error of 0.071 at the coarser step 0.25. We used this lower precision for producing the [training data](../experiments/rowan_capture.py) to be consumed by a separate predictor. The main effect above was measured in single precision.

## Cost of teaching the smaller model

The four training groups were separate from the 48 tuning titles. For each of 37,273 questions we saved the full reader's endpoint scores and three normalized fields, for the marked passage and a different high-ranking passage. The original, earlier teacher computation used different batching and attention arithmetic. Its **choices** provide an additional check of label stability.

| Group | Pairs | Same span as earlier teacher | Input tokens | Passage wordpieces | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| [Fit](../results/rowan_field_fit.csv) | 21,258 | 21,222 | 3,605,953 | 3,286,027 | 189.33 |
| [Spare](../results/rowan_field_spare.csv) | 16,168 | 16,137 | 2,811,302 | 2,564,504 | 147.73 |
| [Extra](../results/rowan_field_extra.csv) | 18,134 | 18,106 | 3,112,647 | 2,834,819 | 163.68 |
| [Stress](../results/rowan_field_stress.csv) | 18,986 | 18,950 | 3,246,110 | 2,958,664 | 171.29 |
| **All four** | **74,546** | **74,415** | **12,776,012** | **11,644,014** | **672.02** |

Across 3,307 batches the padded token charge was 13,047,648. The largest change in an endpoint logit relative to the prior archive was 0.07422 and the largest deviation from unit field mass after rounding was 0.000253. There were 131 changed span choices. Reproducing a teacher in half precision is not an exact contract. The local files for these groups occupy 118,978,688 bytes. Each elapsed time measures capture after loading the source records and before publication. Some other CPU work was running. The [tuning capture](../results/rowan_field_tune.csv) cost a further 19.07 seconds. These are one-time costs of generating training signals. The [student study](../MAPLE.md) must still predict them from the document index and a question.

[Reproduction](../REPRODUCE.md#jw-calculate-how-much-each-passage-word-affects-a-full-answer) · [Earlier, different long-article comparison](ELM.md)
