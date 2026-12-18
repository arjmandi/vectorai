# Freeze an evidence intervention that changes the distribution of replies

[Question](POPPY.md) · [Earlier finite intervention](evidence/ORCHID.md) · [Limit of the present menu](evidence/PEONY.md)

The 480 development questions are being generated. No development outcomes have been examined in this follow-up. Analysis of the previously evaluated 60 books motivated this study. Keep the 60 books completely outside model fitting and setting selection.

## Observations

At each width keep one node per distinct set of literal addresses among the common 220 source policies. This needs the greedy reply of the common reader under the registered prompt for each alternative. Reuse an identical prompt only within a question. Give a downstream policy the question, source pieces, their ordinal word addresses, which earlier policies returned those positions, the realized answer and length, and the same reader's reply without evidence. The blank response is billed. Never use the displacement of another question to choose a reply. All methods may keep that same information, including simple independent maximization. No title, identity, other question, model reference, annotation, original labeled passage or test frequency enters a feature vector. The development and evaluation positions must come from the same 220 policies with exactly the same order. No special capitalization may reveal a book label.

At a fixed width let $S_{ij}$ be Dice similarity of **sets of source positions** and $A_{ij}$ token F1 between two normalized replies, with repetitions and the same zero for blank as on grading. Exact normalized agreement except for blanks is a separate kernel $B$. Source sets with zero combined length use zero similarity. The kernel $Q$ uses source **word types** after normalization, so similar words at different positions have positive similarity. Track the raw disagreement of the normalized, word type and positional kernels. Include the difference to the question-only reply and measures of length, repetition, mention of question tokens, novelty, textual grounding, lexical negation and extent. Give every fitted alternative simple numeric counts about the supplied sources, including numbers of intervening gaps and the methods proposing each node.

## Hypothesis

A vote can be echoed by many overlapping quotations of one passage. Preserve both the conditional vote around a piece of evidence and the sensitivity to suppressing the echo. For candidate $i$, operate on a distribution $p$ over the current width's distinct displays. Initialize with uniform node masses or normalized counts by policy. Consider the differential equation
$$
 \dot p_j = p_j(\bar s-S_{ij}),\qquad \bar s=\sum_j p_j S_{ij}.
$$
Include a separate direction using $Q$. Positive time downweights displays sharing the evidence with node $i$. Use the exact exponential tilt. At time zero record expected F1 and agreement plus the mean similarities. The derivatives of the first two are negative covariances. At times $-4$, $4$ and $16$, recompute each value, shift and remaining concentration. Report uncertainty of the agreement, effective number of alternatives and the magnitudes of changes. When the signal is flat the derivative is zero. This equation describes a reweighting of complete observations and does not simulate removing words inside the model. The same values have a direct arithmetic implementation. No superiority over that equivalent computation is possible.

As a second intervention use the graph formed by the **actual** address inclusions across adjacent widths. Normalize the edge weights by the node's degree. For each node and each possible direction compute immediate agreement along those edges. Then use the continuous random walk with reversion to the node's measured response. Its stationary value solves $[I+t(I-P)]x=b$ at $t=1,4$. A dangling node stays at that node. Give direct baselines the original scores and the one-step messages before using the stationary solution. Test the effect on new decisions. Depth of diffusion, amount of reweighting and the physical word budget are distinct settings.

## Controls

1. **Local** numeric features and identities of proposing policies. No agreement with other nodes except the paid question-only contrast.
2. **Vote** adds ordinary exact and token agreement with a uniformly sampled policy, a uniformly sampled display and a uniformly sampled distinct answer. Include raw neighborhood statistics and similarity kernels. Also return the corresponding untrained majority and minimum expected loss decisions without supervised calibration.
3. **Slope** additionally uses the derivatives at zero and the local cross-moments. 
4. **Tilt** additionally uses the three finite perturbations. Compare with controls that have ordinary binned neighborhoods at distance thresholds 0.25, 0.5 and 0.75 instead of an exponential and a graph. Preserve the derivative-free binned baseline in all comparisons.
5. **Step** uses the direct vote features, the binned neighborhoods and immediate inclusion messages. **Walk** additionally uses the two stationary responses. **Combined** uses the union. As a sensitivity check, keep an equally sized deterministic permutation of the added block within the current question and width while leaving the base inputs fixed.

All learned decisions have access to the full input inventory. Enumerate the stronger free choices with the same observations and compute nested policies from the same scored nodes. Keep absolute and question-centered scores in matched fits. Use separate models for answer F1 and complete quotation. Label-free feature and path tests must include exact formula checks against finite differences, interval counts, iterative propagation and a permutation of node order. The exact fitting, placement and comparison choices will be sealed before obtaining any new labeled development tables.
