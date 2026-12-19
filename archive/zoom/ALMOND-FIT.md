# Can repeated appearances of one position distort recruitment of evidence?

[Panel](ALMOND.md) · [Initial weights](CUMIN.md) · [Shared normalization](https://aclanthology.org/P18-1078/) · [Multi-passage BERT](https://aclanthology.org/D19-1599/)

Scoring across passages has a substantial history. Treat ordinary local and shared normalization as serious controls. Our question is whether changing the unit of normalization to a **physical source position** and teaching the copies to agree adds anything. The initial weights have already seen some training prompts with a correct supplied passage. The collection labels can disagree. This entire follow-up is exploratory.

## Training inputs and targets

Use the same CUMIN weights, tokenizer, page retrieval and optimizer schedule in every arm. Train on the new training titles. Use at most four crops per question for gradient computation. Start with the first four nonempty retrieved inputs, replace the last by the earliest complete textual example if none is present, and otherwise by the earliest partial example if no component is present anywhere in the four. The replacement is confined to fitting. It cannot reach outside the captured 16. The diagnostic uses the first four by rank regardless of labels. Keep short groups, pages without annotations and all failures in the report. An empty group provides no gradient.

Supervise first and last WordPieces of each visible complete human component. Use all such components, including in multi-part answers. Train each endpoint separately on legal word boundaries. Multiple targets at one address count once. When no extractive component is available teach a null answer using [CLS]. A yes or no answer also has no extractive endpoint. The existing downstream verdict decision remains separate. These targets do not by themselves enforce a valid start and end pair and cannot turn an unavailable component into evidence. Track physically repeated endpoints and limit recognition of each predicted contiguous span at evaluation to the earlier 30 WordPiece cap.

## Three loss functions

For each start or end value subtract its own crop's [CLS] logit to obtain $d_i$. All partition functions contain a single unit of null mass. A crop with no target has null as its correct response.

- **Local.** Use independent log loss for each crop. Average over unique target endpoints in that crop. Give a positive crop weight one and a negative crop weight 0.25, normalizing the weights within question.
- **Shared.** Average local loss and the loss obtained by pooling all endpoints for the same question. With one denominator use a uniform target over all positive appearances and score $\log(1+\sum_i \exp d_i)$. Subtract the mean positive score if a target is present.
- **Address.** As in shared but divide each exponential by the number of views presenting its physical endpoint. Give every distinct positive endpoint equal total weight, divided among its views. Subtract the associated mean of the unadjusted positive scores. Compare to the shared control on the identical examples. Physical positions include the page coordinate. Two equal strings at different places stay different.

Use the mean over questions and both endpoints. A padded row contributes neither candidates nor weight. Include all visible words from each admitted crop in the denominator, even if an answer is labeled elsewhere. Null and positive exposure, supervision selection and the 30-piece test limit are common across arms. Keep primary results for all three.

## Calibration and checks

Use two epochs starting at the same weights, deterministic shuffles per epoch, six groups per optimizer step, 17,745,410 trainable parameters (top ten layers and output heads), float32 optimizer state, AdamW with norm clipping at one, 8% warm-up then linear decay from a peak of 0.000015. Use mixed precision without dropout. Compare forward outputs on valid input with CPU float32 and compare loss and gradients with an independent implementation. Verify right padding invariance, finite updates and repeatability before the full fit. If a hardware path fails record it and correct it before fitting. Check the first and last epochs on all internal held titles. Prefer the smaller common held diagnostic local loss, then the earlier epoch. Evaluation input and labels are unavailable for this choice. Report the other checkpoints and retain the baseline.

Use a separate predeclared full-page comparison for display and final answering. Report training cost separately. This training is neither a speed result nor a proof that a field outperforms a direct model.
