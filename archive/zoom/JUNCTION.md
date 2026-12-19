# Can the same question connect distant parts of a passage?

[Current quotation model](evidence/FEATHER.md) · [Why the accuracy of the first quote matters](evidence/DIVIDEND.md) · [What the original design asks](DESIGN.md)

A question can relate a name near the start of a passage to an event at its end. In our previous word equation a change in one scalar anchor has only one route across any cut in the chain, after fixing the coefficients. The rest of the neural reader already has access to attention in both directions. Test whether letting the question words participate in the **equation itself** helps further.

[Bidirectional Attention Flow](https://arxiv.org/abs/1611.01603) and [Dynamic Coattention Networks](https://arxiv.org/abs/1611.01604) couple questions and passages. [Graph neural diffusion](https://proceedings.mlr.press/v139/chamberlain21a) studies deep learning as evolution on a graph. [Virtual nodes](https://arxiv.org/abs/2405.13526) give distant points a short path. [Kron reduction](https://arxiv.org/abs/1102.2950) removes internal variables from a network by a Schur complement. We combine these ideas with the same stored passage features and quotation task as before. The test addresses a specific source of benefit within a trained reader.

## An equation for the relation

For one group let $u_i$ and $v_j$ be local evidence at passage and question positions. Variables $z_i,s_j$ hold their changing states. The coefficients $m_i,n_j$ are positive. Let $c_i$ connect adjacent passage positions. An attention score table provides a distribution $A$ over question positions in each row and a distribution $B$ over passage positions in each column. Couple the two sides with $H_{ij}=a_i\sqrt{A_{ij} B_{ij}}$ for a learned nonnegative strength $a_i$. Padding has zero coupling. Use the negative gradient of half the following expression.
$$
\sum_i m_i\|z_i-u_i\|^2+\sum_i c_i\|z_i-z_{i+1}\|^2+
\sum_j n_j\|s_j-v_j\|^2+\sum_{ij}H_{ij}\|z_i-s_j\|^2.
$$

**Coupled** solves this system jointly. **One exchange** takes the passage anchors as given, solves for all question states, freezes them and solves for the passage states. Both can connect distant passage positions and both solve the path exactly. They differ in whether information can keep returning through a question position. Both models retain the direct attention features of the previous reader. Include the earlier fitted path as a separate reference. It has fewer parameters.

First check the dense solution, sensitivities, whether the cross-cut rank can increase, behavior on constant signals, permutations and padding. Give the cost as a function of passage and question lengths. Test the numerical precision used for training. Prove what changes when the exchange is repeated, including a way to bound the remaining error from local measurements. Keep the presentation of this numerical guarantee separate from answer quality.

## Matched training and assessment

Reuse the [same fitting plan](FEATHER-FIT.md), training panels, hyperparameters, original locator initialization, epoch selection, seed, teacher, alignment features and answer decoder. Keep the earlier learned passage scales. Use four groups, query anchor mass $0.1+\operatorname{softplus}$ of a linear output, and a sigmoid passage multiplier scaled by 1, 2, 4 and 8. Use the normalized question values from the same attention projection as anchors. Log identical parameter and sample identities at initialization and an independent hash of the batches after every epoch. Each run selects its own earliest lowest validation loss. Do not select a comparison using the assessment panels.

The primary metric is **word F1 at the earlier locator's fixed address**, with identical questions for the two newly trained readers. Use 10,000 paired article resamples. A meaningful result should gain at least one full point at the pooled mean on the original 30,000 questions over one exchange, have a positive lower endpoint of the paired 95% interval and also improve on the previous path reader. Report each original block, SQuAD development, AdversarialQA, exact answers and cost. A change of operator at use time with weights held fixed is a separate sensitivity test. Count failures as well as improvements. These samples have been used before. A single paired training seed and resampling articles provide no guarantee for a new subject or a new training run.
