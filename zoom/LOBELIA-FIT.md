# Can training the final attention path improve the delivered answers?

[Scientific question](LOBELIA.md) · [Unchanged input coverage](results/lobelia_inputs.csv) · [Earlier adapters](MYRTLE-FIT.md)

## Local response

Let each batch contain full four-version training groups at a common width within each group. Fit only the supported labels. Within a group consider every unordered pair $i,j$ having different supported answers $a,b$ and different visible premise token sequences. The question is identical. Align premise subwords using the standard Python matching blocks with the autojunk heuristic off, always orienting the two inputs in lexicographic order first. Mark every subword outside those blocks. Never mark a special token or question. On a given side of an insertion the mask may be empty.

For each pair define
$$
m=\big(z_{i,a}-z_{i,b}+z_{j,b}-z_{j,a}\big)/2,
$$
where $z$ is the three-way classifier score. Preserve the final attention query of the classification token, its residual stream and the complete hidden states. Remove the marked keys for that pair at just that query in the final layer. Apply the same classifier, sharing dropout masks downstream across copies, to obtain $m_0$. The exact integral of the change in swap margin as the visibility weight of those keys rises from zero to one is $m-m_0$. No example obtains a label by integrating alone.

Use $C$ for ordinary cross entropy and $G$ for the [existing group loss](MYRTLE.md), with unsupported entries masked. Let $S$ be the average $\log(1+\exp(-m))$ over eligible pairs of the batch and $R$ be the average $\log(1+\exp(m_0-m))$. Set these means to zero on a batch with no eligible pair. For a control $R'$ replace the marks by a cyclic shift within each premise, minimizing overlap with the actual marks. Resolve ties by distance from half a turn and then smaller indices. Keep the eligible pairs unchanged. This generally places masks elsewhere. It cannot guarantee that a shifted mark falls on an irrelevant word.

| Reader | Training criterion | What changes |
|---|---|---|
| ordinary | $C$ | Per-answer baseline |
| grouped | $G$ | Charge errors together |
| exchange | $G+0.5 S$ | Reward the right direction |
| **localized** | $G+0.5 S+0.5 R$ | Also reward the localized response |
| moved | $G+0.5 S+0.5 R'$ | Same number of positions, moved |

All use the same forward shapes during training. Use the same frozen low-rank topology as MYRTLE, with rank 16 and 1,108,227 trainable numbers. Keep the same six-epoch schedule, AdamW, initial seed 180713, clipping, batch limit 2,688 positions and update rate function. Use the English checkpoint in [the plan](LOBELIA.md). Verify padded MLX predictions on 48 training inputs spanning token lengths against the Hugging Face model in float32. Require maximum absolute error below 0.1 in the three final logits and agreement for every reference margin above 0.2. Test the swap and local losses against independent numerical calculations. Inspect early updates on training alone for nonfinite derivatives and memory. Reproduce the first checkpoint's development logits independently. Store each winning checkpoint and its development predictions privately. Keep numerical hashes, training counts, costs and group scores public.

## Selection and grading

Run the unmodified inference graph on a single question and its display. Masking and other versions are forbidden during serving. Use a canonical batch size of 16 with a multiple of eight sequence width determined solely by that input. Never count duplicates used for padding as additional answers. Verify a separate slot permutation. Pick each model's epoch by the sum of complete groups over three widths on development, breaking ties by the least width count, the sum of individual correct answers, then the earlier epoch. No fitting on the 1,110 development requests or test labels. Lock every arm and every prediction before grading. Preserve the comparison menu, resampling, controls and full denominators in [the original plan](LOBELIA.md). This is an exploratory endpoint. Fitted blends or changes to threshold, mask rules, precision or hyperparameters require separate reporting.
