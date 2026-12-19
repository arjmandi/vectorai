# Can we change the memory layout without changing the model’s answer?

**Yes on the first diagnostic story, if the question occupies the same physical positions every time.** Three ways of grouping the same stored heads then gave identical scores for every answer on all 18 questions. In the original order a layout change affected one answer. A wider arithmetic format alone left large changes in some final scores.

[Original pilot](../MATCH-TRIAL.md) · [Investigation](../MATCH-DRIFT.md) · [Conditions for invariance](../THEORY.md#615-give-each-attention-summand-an-address-independent-of-padding) · [First stop](../results/folio_drift_first.csv) · [Source checks](../results/folio_drift_values.csv) · [Local comparison](../results/folio_drift_layers.csv) · [All requests](../results/folio_drift_orders.csv)

## What failed?

We had 288 stored key and value heads in 36 layers. Their length ranged from 50 to 1,764 entries including the original boundaries. One implementation placed the heads in groups of similar lengths. Another used a separate group for each length and a third padded every head in a layer to the longest one. Within a group with variable lengths, ignored slots received exactly zero attention. The positional encoding on the question continued to use its original book position in every case.

The engineering test on two shortened suffixes passed. On the first whole training story the maximum change in a letter score with no padding reached 2.25, exceeding the preset 0.5 investigation threshold. The pilot halted before checking the per-layer maximum layout. We repeated the reference fit and compared all original heads and every valid key, value and log weight. **The three groupings held exactly equal entries.** All three original calculations reproduced themselves. We used no accuracy labels for this investigation.

## Which numbers differ?

The rows below compare the indicated grouping with the default within the same order and precision. Each question has four candidate scores. The last column counts changed decisions.

| Attention order | Calculation | Alternative | Any difference | Above 0.5 | Maximum | Letters |
|---|---|---|---:|---:|---:|---:|
| Story first | Native | No padding | 17 | 4 | 2.25 | 0 |
| Story first | Native | Layer maximum | 18 | 7 | 1.50 | 1 |
| Story first | Float32 | No padding | 18 | 2 | 0.75 | 0 |
| Story first | Float32 | Layer maximum | 18 | 3 | 2.00 | 0 |
| **Question first** | **Native** | **No padding** | **0** | **0** | **0** | **0** |
| **Question first** | **Native** | **Layer maximum** | **0** | **0** | **0** | **0** |
| Question first | Float32 | No padding | 0 | 0 | 0 | 0 |
| Question first | Float32 | Layer maximum | 0 | 0 | 0 | 0 |

When the story came first, extra padding shifted the question. We moved each question to the beginning of the array, followed by the retained story entries with padding only at the end. Access to the question is still causal. The story is always visible. The rotary coordinates did not move. This preserves the mathematical function and fixes where each valid term lands inside the reduction. Changing the order itself shifted all 18 default score vectors, by up to 1.5, while leaving the 18 default letters unchanged. The new reader is a different numerical implementation. It does not claim to give more accurate answers.

## How can a local discrepancy grow?

For the question with the largest original discrepancy we held the input to each layer fixed at the default trajectory. Under native attention, removing padding changed only **23 of 16,367,616** local output coordinates. Padding the entire layer changed 176. The largest change was 0.015625. With the new order none of those coordinates differed for either rearrangement, at either precision. This is a fixed-state diagnostic. The real model makes its own later queries from earlier answers.

We also compared against independent, unpadded float64 sums on twelve query positions per head and layer, including the first and last. With float32 attention on the original rounded operands the largest scaled error was 0.00000336 or less, below the 0.0001 check. Native attention had about 0.589% relative root mean squared error over those probes. A check at one layer does not bound the combined downstream change.

The largest source value in one head was 24.25. Its fitted maximum was **76,288**. Across the 288 heads, 98 had a fitted value exceeding 1,000 in absolute magnitude. The reference regression reported no fallback. This is consistent with the amplification possible in an unregularized fit. Without a controlled intervention it does not prove that these large values caused the final changes. A [regularized displacement](../THEORY.md#616-large-fitted-values-can-make-a-small-score-error-costly) has a separate bound.

## Consequence for the comparison

The original 43-method training pilot retains its original assignments, primary reference and 0.5 diagnostic. We keep every discrepancy in the repeat. A timing for a differently grouped calculation needs a corresponding answer comparison. The new ordering deserves separate evaluation on other shapes and on the target hardware before using any savings. This finding concerns one story, one model and one GPU implementation.
