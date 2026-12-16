# Can we speed up a published reader and preserve its answers?

**On 192 fresh questions the new calculation took 38.55 seconds, down from 72.91 with the full grid.** A carefully optimized direct method needed 39.79. All three returned the same text and addresses on the timed panel. Changing the display of an existing score grid was much cheaper than rescoring the grid at every price.

[Model and scope](../DIAGONAL.md) · [Frozen timing plan](../DIAGONAL-TEST.md) · [Algebra](../THEORY.md#396-which-span-scores-can-survive-a-learned-field) · [Selected methods](../results/diagonal_selection.json) · [Measurements](../results/diagonal_valid_services.csv) · [Paired comparisons](../results/diagonal_valid_times.csv) · [Reproduction](../REPRODUCE.md)

## Which work can we remove?

[SpanQualifier](https://github.com/nju-websoft/SpanQualifier/blob/7762c188b0fd6afe2b70ea1157b401b6d587e9c3/run_SpanQualifier.py) gives a score to each possible start and end position of an answer in a document. We used the [released neural weights](https://huggingface.co/ivabojic/deberta-v3-base_MultiSpanQA/tree/e30b0b5d2dc4b89fb96eb0cd601fe4123ca86f72) on MultiSpanQA. The original implementation constructs square arrays, including pairs that cannot be returned. This is a discrete learned field of potential answers. No continuous gradient assumption is needed.

* **Remove impossible positions.** A five-by-five filter needs some positions just outside the legal band. We derived how many, bounded the effect of the large rejection penalty in the original network and kept those neighbors in the correct layers. This permission was shared with the direct control.
* **Reuse the expensive products.** Project the beginning, end and position features once and combine them at each valid pair. Keep the actual local normalization and final nonlinearities. The channel computation can be moved because it is linear up to that point. All three versions still run the full language encoder on every new request.
* **Separate decisions from model evaluation.** A different display threshold only changes which already qualified answers pass. Store their addresses and scores. Compare all 17 thresholds byte for byte against direct application of the same decision to the same neural output.

We compared direct patch gathering, tiling, a sheared filter, strided windows and versions using a smaller projection before aggregation. [Twelve training cases](../results/diagonal_profile.csv) selected the implementations. No timings or grades from the validation inputs entered those choices. The wide configuration follows the training rule giving an end minus start limit of 77. The narrower configuration uses eight and retains the padding behavior of the release example. Do not compare their accuracy as if they were the same service.

## Whole requests on one CPU thread

All times in the table are seconds for 192 requests, averaged over three independent processes per row. The total includes one model setup, tokenization, the unchanged encoder, the score head, decision and serialization with source addresses. The peak is the highest process RSS in decimal GB among the three runs. Interpreter startup is priced separately. Five of these 192 inputs were clipped by the original context limit.

| Configuration | Procedure | Setup | Encoder | Score head | Total | Peak GB |
|---|---|---:|---:|---:|---:|---:|
| Wide | Dense | 2.64 | 31.31 | 38.57 | 72.91 | 6.86 |
| Wide | Direct gathering | 3.00 | 31.05 | 5.49 | 39.79 | 1.48 |
| Wide | **Factored** | 2.58 | 30.84 | 4.88 | 38.55 | 1.45 |
| Narrow | Dense | 2.41 | 31.60 | 39.78 | 74.20 | 7.25 |
| Narrow | Direct windows | 2.82 | 30.89 | 1.14 | 35.08 | 1.46 |
| Narrow | **Factored** | 2.41 | 30.83 | 1.09 | 34.56 | 1.47 |

The score head alone became 7.90 times faster against the wide dense implementation and 1.12 times faster against direct gathering. The observed full-service ratios were **1.891 [1.782, 2.014]** and **1.032 [1.027, 1.036]** respectively. The three individual ratios against direct gathering ranged from 1.011 to 1.057. The intervals resample 192 question groups 10,000 times and adjust the two primary comparisons together. They condition on this machine and these runs. With imports also included the two observed ratios were 1.874 and 1.035. Much of the apparent speed gain was available simply by restricting the computation to a band.

With the narrow configuration the analogous service ratios were 2.147 [2.037, 2.264] against the full grid and 1.015 [1.013, 1.017] against direct windows. A smaller output band can make the full-grid comparison look especially strong. The fastest direct implementation receives the very same band.

## Repeated changes to one question

For the wide factored implementation the 3,264 displays per run cost about 31.38 milliseconds to prepare the addresses and 9.77 milliseconds to serialize all 17 views for every request. Repeating the threshold operation directly on the same scores took 473.77 milliseconds. The ratio is **11.51×** including preparation. The direct gathering implementation obtained its own 11.57× using the same display trick. This is a reusable operation for either reader. A new question still pays for the 192-request service above at its own length.

The [18 timing processes](../results/diagonal_valid_process.csv) issued 3,456 central responses and 58,752 extra views per display method. All central and zoom hashes agreed with the respective dense service. This result is independent of whether the answer matches a human annotation. The [full validation procedure](../experiments/diagonal_validate.py) compares logits and text locations across all 1,959 inputs before the label-based evaluation.

## Do those answers survive the larger comparison?

Yes for both configurations on [all 1,959 expanded validation requests](../results/diagonal_summary.csv). We rechecked three thresholds per question, comparing the original dense calculation with each alternative on its own configuration. All **23,508** comparisons reproduced the token pairs, character addresses and answer sets. The largest absolute deviation in the last scores was 0.00001431 after rounding up. The wide factored version stayed below 0.00000859. The numbers are close in floating point. This does not imply equality of individual score bits or a proof for every future question.

The wide model had 136,871,378 square positions, of which 30,615,083 were legal. The compact strip retained 36,415,315 including the filter margin. Across all three thresholds it emitted 2,979, 3,770 and 4,427 normalized answers, counting each question separately. All versions inherited the same truncation on **73** inputs. The narrow padded configuration produced 3,804 names at its center.

The checkpoint uses the public DeBERTa fast tokenizer with the pinned SentencePiece data. The local Transformers conversion warns that an unknown piece may lose byte fallback. It also issued its Mistral regex warning when processing this local configuration without a version field. The pinned encoder has model type `deberta-v2`. We kept the tokenizer used by the direct reference, without applying a Mistral-specific replacement. These tests establish equality given that shared preprocessing. Tokenization under another release may differ.

[Per-question audit](../results/diagonal_validate.csv) · [Answer quality on both releases](ENUMERATION.md) · [Committed address hashes](../DIAGONAL-REPLIES.sha256)
