# Can a shorter neural path still locate a complete quotation?

[Preparation and selection](POOL-VIEWS.md) · [Earlier reader training](SHORTCUT-FIT.md) · [Compact controls](SLIM.md) · [Fast search](SPRUCE.md)

The earlier [step distillation](evidence/SHORTCUT.md) experiment asked for a short exact answer. A different question is whether a coarser approximation to that path can still tell us **where to look** in the source. A reader can move several words away from the correct endpoint and still be useful for selecting a larger excerpt. We can test that possibility without changing a candidate list or asking for any additional training labels.

## Common data and frozen models

Use the unmarked passages, the Bekko memory built passage first, and the same 32 regions for every question. Keep the tokenization, original spelling, selected local word coordinates and cap of 512 pieces. Run each neural reader on exactly the same 96,000 question-region pairs from 100 books. Keep raw endpoint and margin scores, eight start candidates and their mass, other confidence and position signals, together with the work observed at each site. Capture all 32 only for counterfactual evaluation. Never give an unseen answer to a policy.

1. Keep the original twelve-layer, 384-coordinate reader as a reference. Run it again on this set alone. Compare with its previous calls on the larger union of retrievers to identify changes due to batching.
2. Transfer the six frozen four-, six- and eight-layer readers from the [previous experiment](results/shortcut_winners.csv). At each depth compare the same architecture distilled using final scores alone with the one that additionally learned changes over intermediate states. No student is fine-tuned on the books. An improvement against the matched endpoint student would support transferring the trajectory training objective.
3. Include all six [released readers with matching word pieces](experiments/slim_checks.json). They include [TinyBERT](https://huggingface.co/haritzpuerto/TinyBERT_General_4L_312D-squad), [a MiniLMv2 reader](https://huggingface.co/VMware/minilmv2-l6-h384-from-bert-large-mrqa) and [ELECTRA](https://huggingface.co/mrm8488/electra-small-finetuned-squadv2). They have different training histories, widths, attention heads and layer counts. See [TinyBERT](https://aclanthology.org/2020.findings-emnlp.372/) and [MiniLMv2](https://arxiv.org/abs/2012.15828) for related distillation methods. The local transferred students use the specified trajectory loss. No outside training recipe is claimed to be reproduced.

Hash and check the locally restored weights. Require the exact same number of input tokens at each site, no split calls on this collection, no padding of the saved unpadded bill, and the same reference tokenizer. Warm up on the first fitting book. Use cyclic order for the 13 models. Report all charges, including padding and elapsed times, separating model computation from tokenization and postprocessing.

## What counts as a gain?

For $n$ tokens, hidden width $d$, intermediate width $f$, $L$ steps, and an optional embedding width $e$ with a distinct projection, charge the principal dense multiply-accumulates
$$
 M(n)=n\big[L(4d^2+2df)+2d+\mathbf{1}_{\rm project}ed\big]+2Ldn^2 .
$$
This includes the two output logits. Charge the executed padded shapes separately. Neither formula prices normalization, softmax, embedding lookups, memory transfers, search, setup, launch overhead or elapsed time. The metric for selecting schedules is the sum of $M(n)$ for their unpadded joint reader calls. All share the same book and question encoder. A separate complete service trial is necessary to claim faster delivery.

Use 24 books for fitting the same downstream targets, 16 for validation and 60 for evaluation, with 30 questions per book. Retain all three excerpt sizes and previously used denominators. Precommit the choices, controls and thresholds before any new test grades. Check the effect of replacing the trajectory objective by ordinary endpoint training on exactly the same schedules and compare with stronger alternatives, including fixed policies allowed to mix. The earlier threshold of 2,682 on the 5,400 evaluation views is primary. Secondary thresholds charge the best new fixed score and match achieved quality. Include elapsed speed, memory, and mismatches against earlier readers when interpreting results. Repeated use of the same evaluation collection makes this exploratory.
