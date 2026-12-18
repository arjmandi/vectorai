# How much source processing could a contrastive reader share?

[Design](../HEATHER.md) · [600 book and depth combinations](../results/heather_inputs.csv) · [One flow per attention head](../THEORY.md#1043-an-attention-flow-with-fixed-end-measurements) · [Resolution bound](../THEORY.md#1044-bounds-for-every-resolution-without-a-second-language-model-call)

**At five retrieved passages, reusing identical source prefixes would reduce a count of 7.67 million input tokens to 4.98 million.** The calculation uses the actual rankings for all 3,000 questions and all 100 books. Each source prefix is independent of the question. No correct passages are supplied. It counts prefix tokens only. Distinct question suffixes have to be read each time.

| Passages per question | Question and source pairs | Distinct prefix locations | Source prefix tokens per pair, summed | Source prefix tokens once per location | All shared input tokens including suffixes |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,000 | 2,904 | 1,412,926 | 1,348,588 | 1,417,087 |
| 3 | 9,000 | 7,169 | 4,523,331 | 3,427,591 | 3,625,373 |
| 5 | 15,000 | 10,430 | 7,671,016 | 4,984,551 | 5,306,596 |
| 8 | 24,000 | 14,164 | 12,309,298 | 6,703,014 | 7,205,666 |
| 10 | 30,000 | 16,074 | 15,451,253 | 7,573,097 | 8,193,257 |
| 20 | 60,000 | 22,503 | 31,460,012 | 10,447,197 | 11,639,292 |

## How to read these numbers

A prefix contains a single original passage together with two delimiters preceding a question. Equal text at distinct source locations is charged twice. The last column also charges five tokens per fixed contrast per unique prefix and each actual question for every requested passage. At depth five this adds 52,150 and 269,895 tokens. Processing all the distinct prefixes as a batch would use knowledge of which passages the queue needs. A live service would have to pay to write them all, rebuild them on demand, or retain them between requests and account for memory and eviction. Every competing method can use the same sharing.

The longest prefix contained 7,555 model tokens. The longest question contained 39. The same source can account for very different amounts of compute even at equal token totals. This calculation neither measures a wall-clock gain nor evaluates quality. It does not enter the 10,000-request cost result.

## What changes in the science?

The [SAGE attention formula](https://arxiv.org/pdf/2604.15583#page=5) measures how strongly each word attracts attention. Its [fixed contrast](https://arxiv.org/pdf/2604.15583#page=6) subtracts the response to a generic request. The new question is whether a word can attract attention partway between the two distributions but lose it again before the final observation. The [replicator equation](../THEORY.md#1043-an-attention-flow-with-fixed-end-measurements) defines that interpolation. Every statistic is a function of the two measured endpoints. An advantage over raw subtraction would require a comparison to direct models with access to both endpoints.

We checked literal round trips for each input token sequence, source offsets for every non-whitespace word and the correspondence of every ranking to its precommitted book. Space-only tokens are identified separately. The census was repeated and verified using [the input code](../experiments/heather_inputs.py).
