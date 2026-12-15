# Can a reader trained for six layers close the quality gap?

[Unseen relationships](ABSENCE.md) · [Earlier exits](evidence/EXITS.md) · [What a time saving means](ABSENCE-SERVE.md)

We have already seen the test results of the twelve-layer readers and the early exits. We have **not** trained or graded the following models. This is a new, exploratory attempt on the same release. The important alternative to selling additional computation is to make the half-price answer good in its own right. A competent fixed-cost model could also overturn an apparent gain from adaptive depth.

## Interventions

Start from the same pretrained [MiniLM question reader](https://huggingface.co/deepset/minilm-uncased-squad2). Retain blocks numbered 1, 3, 5, 7, 10 and 12, counting from one. Keep the end of the network that feeds the original answer projection. Train all six blocks, that projection, the position and segment embeddings and input normalization. Freeze the word table. No attention head, cached answer or label from a different fold may be used. The four schedules start from identical weights and use the same fitting rows, dropout seed and minibatches.

| Schedule | Target from the data | Additional information during fitting |
|---|---|---|
| Endpoints | First annotated opening and closing, or null | None |
| Sets | All non-overlapping quotations, or the empty set | None |
| Taught endpoints | As for endpoints | The twelve-layer endpoint model's distributions over starts and ends |
| Taught sets | As for sets | The twelve-layer set model's distribution over **all** allowed sets of quotations |

Use only the fitted teacher of that fold on that fold's fitting examples, never for a test prediction. Use teacher and student temperature 1.5, 30% hard cross-entropy and 70% teacher divergence times squared temperature for the two taught models. Compute the complete divergence using expected boundary counts. Do not select a few likely paths or replace the distribution over sets with independent choices. Compare against conventional endpoint distillation with the **same** temperature, weighting and model size. Report teacher preparation separately. This transfer uses extra training work. It saves inference only if a fresh call is cheaper at acceptable quality.

Train for two passes over the usable first 384 examples per training relation, AdamW, initial warmup to $4\times10^{-5}$, weight decay 0.01, gradient clipping at one, seed 61086, minibatches up to 3,072 padded tokens and 64 examples. Lock the final checkpoint with no selection among epochs. The extra 128 per relation are available for calibrating future adaptive work. Tune a single refusal threshold on that fold's 600 development occurrences. For the set models return a set as in the original comparison. Preserve the earlier single-answer decoding for the independent endpoint alternatives. Score all tests only after locking these choices.

## What will decide it

1. Average official F1 over all ten folds as in [the earlier study](ABSENCE-DECIDE.md). Include stricter text order, correct-positive counts, negative rejection, deduplication and cases with several marked values. Baseline quality floors are within one absolute point of the twelve-layer set model on **both** F1 and correct answer or refusal. Passing on point estimates is distinct from bounding a loss with high confidence. Exact output agreement is stricter still.
2. Primary comparisons with the six-layer taught set reader are F1 against the taught endpoint alternative, plain sets, plain endpoints, original full sets and original hard half-work reservation. Add correct answer or refusal against full sets. Use 5,000 paired property resamples across both appearances of each property, recomputing official fold metrics in every draw. Use two-sided 95% intervals with Bonferroni adjustment for these six contrasts. Do not choose the most favorable test configuration as the main one. Retain all four in future fixed-depth envelopes.
3. At six layers the unpadded transformer token-layer bill is exactly half. Report live service on the identical 10,000 distinct requests with billed tokenization, decoding, weights and returned addresses. Time two opposite orders, with a direct endpoint and set competitor, like the prior service. Do not turn a training win, a warm batch throughput estimate or a halved layer count into a claim of 2× lower total cost.

[Patient distillation](https://aclanthology.org/D19-1441/) and [TinyBERT](https://aclanthology.org/2020.findings-emnlp.372/) established strong smaller transformers. [Structural knowledge distillation](https://aclanthology.org/2021.acl-long.46/) gives a general factorization of the expectation. [E3-Pruner](https://aclanthology.org/2026.emnlp-main.38/) includes learned masks and adaptive supervision on a different model family. Here we test an explicit, fixed-depth control and a two-state computation for arbitrary numbers of quoted spans. None of the other papers' latencies or scores are comparable measurements on this workload.
