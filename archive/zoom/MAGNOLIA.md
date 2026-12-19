# Can we locate evidence by explaining why a question was asked?

[Motivation](CAMELLIA.md) · [Earlier reader](AZALEA.md) · [Goals](GOALS-UPDATE.md)

At the shortest width, 376 of the 485 affordable misses in the preceding exploratory study showed none of the required words. At 224 words this was 212 of 287. Test a new model of the relation between the **observed question** and a source. No access to a correct quotation, source label, answer or candidate score derived from the reference at inference time. The 60 final books have been used before. All results are exploratory.

## Direct question likelihood

[Sachan and colleagues](https://aclanthology.org/2022.emnlp-main.249/) rank passages using the likelihood of generating the question from each passage. Adopt that as a strong direct signal, using [FLAN-T5 small](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) and a fixed English request. Read the eight previously nominated neighborhoods per request at their original coordinates. Score every observed question token including the end symbol, conditioning only on its earlier tokens and the prompted source. The direct reader also gets ordinary cross-attention, all token likelihoods and direct encoder features. Log and charge these additional measurements. Keep all earlier observations. A first, unscored batch on eight training neighborhoods checked the cost of the forward and reverse operations.

## A continuous intervention that starts with no source signal

Let $H$ be the complete final encoder memory. At every decoder cross-attention, multiply memory row $H_j$ by $s_j$. The same multiplier affects every key and value projection, at every layer. This model has linear bias-free projections. At $\mathbf s=0$ every projected value is zero and all residual cross-attention contributions vanish. The decoder sees only the earlier question tokens. At $\mathbf s=1$ it receives the ordinary full encoded memory. Preserve prompt and end rows in this calculation. Credit them separately from visible words.

Define $F(\mathbf s)$ as the mean log probability of the supplied question under this decoder. At uniform exposure $t$ define a vector field $f_j(t)=\partial_{s_j}F(t\mathbf1)$. Integrate the equation $A'_j(t)=f_j(t)$ with $A_j(0)=0$. Then

$$
\sum_j A_j(1)=F(\mathbf1)-F(\mathbf0).
$$

This is [integrated gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) applied to contextual memory. Test a decomposition over attention heads, receiving positions and key versus value effects. Keep both signs and absolute variation. An encoded row can carry information from any source location. Attributing a change to the row does not prove that the corresponding raw word caused it.

## Numerical tests before fitting

Check the schematic identity on synthetic attention heads and numerical equality to the library model with the same padded tokens. Check a single-input replay. On the first 24 training proposals, measure the original likelihood, null likelihood, directional finite differences and the convergence of word contributions at increasing Gauss–Legendre resolutions. Check attribution to prompt positions, end tokens and padded rows. Verify that cached key/value projections can be reused across exposures and match projections at the changed memory. Choose a practical resolution using only numerical convergence on this pilot. Publish errors, finite costs and checksums, keeping every actual text and hidden state local. The quality test must keep the original 1,800 final requests, the protected word limits and all stronger observed controls. Fix the regression, comparison and development selection rule separately before their outcomes.
