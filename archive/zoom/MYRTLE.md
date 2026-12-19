# Can training the reader itself make it respond to a change in meaning?

[Observed obstacle](evidence/DAISY.md) · [Earlier held views](BLUEBELL.md) · [Original CondaQA release](https://github.com/AbhilashaRavichander/CondaQA) · [Checkpoint](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)

The larger frozen model still left the answer unchanged for 785 of 1,107 required changes at full width. This is a new exploratory study on the same data. The question is whether a loss targeting failure of a *whole edit group* helps when it can alter attention within a pretrained reader. Earlier calibrated readers only adjusted the map from fixed outputs to decisions. This is a scientific test of the training signal. Neither the accepted source nor other versions of the passage are made available as extra inputs.

## Why this loss?

For every training question group and width, take each labeled version $i$ and incorrect alternative $c$. Let $d_{ic}$ be the logit of $c$ minus the logit of the correct response. Use

$$
 L_G=\log\left(1+\sum_{i\in G}\sum_{c\ne y_i}\exp(d_{ic})\right).
$$

Any ranking error in the group makes $L_G\ge\log 2$. The loss is the negative log probability of the correct assignment when its competitors are every single substitution. It is also a smooth maximum over the bad margins. Change one version and the others influence its gradient but do not enter its forward prediction. Compare ordinary mean cross-entropy, this joint loss and the same loss on randomly regrouped rows within the same batches. In all three optimize the same attention adapters of the multilingual NLI model using the same supervised versions. Do not select by test accuracy.

## Fixed inputs

Use the earlier frozen passage/question splits and the [identical nested displays](BLUEBELL.md) at 48, 112 and 224 words plus a question-only control. Tokenize the rendered passage as premise and unaltered question as the second sequence, with the checkpoint's own special tokens. Verify every original view hash and check that all sequences fit. Use the entailment, contradiction and neutral classes to initialize yes, no and unknown respectively. This is an initialization, not an assumption that questions are hypotheses. Use the released checkpoint already used for [independent NLI checks](experiments/nli_parity.py). Do not use any existing entailment responses as targets.

Train on the 5,832 existing training rows. Use exact normalized yes, no and unknown labels for the three-choice model. Mark every other answer outside the prediction vocabulary and keep these rows in every evaluation denominator. Use 1,110 development requests for model selection. Test all 7,240 without changing displays. Score exact individual answers, every available group, all complete four-version groups, required changes, required stability, earlier correct responses lost, and success through all levels. Preserve the earlier question-only controls. Compare all relevant frozen and matched ordinary alternatives and a regrouping control in 10,000 paired passage draws, picking the best control again per draw. Use the mean group score across nonempty widths for development selection and report all widths. Test logits and argmax decisions must be produced one version at a time or in ordinary independent batches with no edit indicator, group or true response.
