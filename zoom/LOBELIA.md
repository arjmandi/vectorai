# Can we teach the reader where a change of meaning happens?

[Failure of an output correction](evidence/BEGONIA.md) · [Loss of direction](evidence/EDELWEISS.md) · [Previous adapter training](MYRTLE-FIT.md) · [Original test](https://aclanthology.org/2022.emnlp-main.598/)

**Exploratory scientific study.** If the reader can get the direction right without making two correct choices, can learning from the location of the change help? Keep related passages together only during training and evaluation. No other version, question identifier, label, difference mask or answer key may enter a serving call.

## The comparison we need to beat

The best earlier models at 48, 112 and 224 words achieved 564, 615 and 614 complete groups of 2,057. The leaders used different choices and the two longer results used retrospective inputs. Retain all 2,259 earlier settings and add ordinary competitors with exactly the same new encoder, calls, displays, tuning budget and optimizer. Use the same raw independent scores for this first comparison. A separate intervention should be needed to make any claim about fusing readers.

[The original paper](https://aclanthology.org/2022.emnlp-main.598/) places its strongest reported all-version consistency near 42% and [a later study, Table 2](https://arxiv.org/abs/2609.13685) gives 33.4% for a RoBERTa-large trained with affixal negation cues. These are external full-context reference points. Token limits, label normalization, training data and model budgets can differ. The direct claims here concern a controlled local comparison alone.

## A local experiment inside the reader

Use the [English DeBERTa-v3-base checkpoint trained on MNLI, FEVER and ANLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/tree/6f5cf0a2b59cabb106aca4c287eed12e357e90eb) instead of the earlier multilingual backbone. Keep the low-rank capacity and three answer labels. Verify the frozen reader against a reference implementation before training. Recover the exact BLUEBELL views. Fit only on the 5,832 existing training rows. Select epochs on development. Refuse truncation, preserve identical inputs and use deterministic widths for inference.

For each supervised training question and display, align the visible premise tokens of every pair of versions, without using the answer to align them. Mark the tokens that differ. A blank side of an insertion has an empty mark. On a label change from $a$ to $b$, the two fully visible versions should favor $(a,b)$ over the swapped assignment $(b,a)$. Train a loss on this contrast. Then ask how much of that preference passes through direct attention to the changed premise tokens. Intervene only on the final classifier query, reducing the visibility of the marked keys from full to zero while keeping the contextual embeddings fixed. Score both endpoints with the same network. The change in the swap score is the integral of a local directional derivative. Favor positive response, and include a control moving the same count of marks to other locations. No intervention occurs when serving.

This integral is specific to the last attention computation. Earlier layers can carry the same information indirectly. The different text can also come from a different sentence being selected. Do not equate any nonzero response with a causal claim about a person's interpretation of a word. Diagnose absent tokens, identical inputs and collisions separately. Count every unavailable prediction as a failure.

## Predictions to freeze before evaluating

Train five readers with the same initialization, batches, number of updates and scheduling. Include independent classification, ordinary grouped loss, an additional exchange contrast, an additional local response term and a moved-mark control. Freeze weight conventions, selection, audit and controls before fitting. The primary reader is the one trained with the local response. Unlike a calibration intervention, the test changes the representation receiving the learning signal.

Require a positive lower bound at 48, 112 and 224 words and on their mean for complete groups against the strongest equipped alternatives. Reselect inside each of 10,000 paired original-passage resamples, seed 905741, with simultaneous limits. Also compare with the exchange-only and moved-mark controls to identify what the new term contributes. Keep all 700 passages, 7,240 decisions, 89 unsupported references, 2,057 groups, 1,402 complete quartets and 1,107 scope changes, including 157 supported changes involving unknown. Report any gain that relies on losing a previously correct answer. Reader timing on supplied passages cannot answer the 10,000-request service question.
