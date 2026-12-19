# Can we resolve conflicts between zoom levels?

**Motivation recorded before the additional solver.** With [lexical validation replies](results/clause_view_lexical_dev.csv), 614 mentioned statements and the same underlying probabilities, the primary short-first chain reaches 46.69% correct with all evidence across the three caps. Fixing the broadest view first reaches 52.33%. Allowing the display to withdraw words reaches 52.50%. The earlier primary comparison stays in place. These are development results. No shared reader or test-set display scores have been seen.

## Hypothesis

The main obstacle can be the *choice to spend* every available word when a later level may need a much longer supporting span. Maximize expected completion across all requested budgets jointly. The previous objective at any single budget is unchanged. For $A_1\subseteq\cdots\subseteq A_m$ with $c(A_k)\le B_k$ maximize

$$
\frac1m\sum_{k=1}^m \Pr(H\subseteq A_k).
$$

Use the same held-out model of evidence as [the main comparison](CLAUSES-CHOICE.md). Conditional on $H\ne\varnothing$ the objective is a common positive affine transformation when the conditioning event has positive probability. Require the previous classifier's correct answer in the main empirical metric. It is fixed across all view orders. Neither prior guarantees correct calibration.

## Algorithm and controls

- Solve the levels independently under current locks. This is an upper bound. A nested result solves the whole problem. Otherwise branch on an item shown early and hidden later. Force its arrival by the conflict time or strictly after, propagating every implied lock, with the most promising upper bound first. Reuse an old optimum whenever it remains feasible. Start with feasible paths anchored at each single level. Record incumbent and upper bound in case of interruption. The [incremental knapsack literature](https://arxiv.org/abs/1311.4563) discusses irreversible purchases across periods. [Conflict-based search](https://cdn.aaai.org/ojs/8140/8140-13-11667-1-2-20201228.pdf) separates independent subproblems and conflicts in another domain. Here the subproblem values are joint success probabilities and locks concern release times.
- Main extra solver uses at most 128 expanded conflicts per document-statement pair and stops when the maximum possible further increase in mean completion conditional on a mention is at most 0.001. Record commitments before branching and at 1, 4, 16, 64 and 128 expanded disagreements. Use posteriors only. Check both the chain and the independent marginals. Test small problems by exhaustive assignment of all reveal times. Examine the broad-first guarantee and measure the actual regret certificate over all statements, including those with no annotated evidence. Measure the warm stage cost and solution work, also for the direct alternatives.
- Additional primary for this follow-up is the **shared** one-pass, positive-dependence joint solver on the three word caps. Score the same document outcomes as above, paired against the broad-first positive-dependence policy, the best nested development direct rule from the original list, and the same joint solver with independence. Use 5,000 document resamples and adjust these three intervals together. Report an independent optimum with fresh selection, signed support, withdrawals, words, the feasible ceiling, changes on adverse subsets and the corresponding short-first outcome. Extra comparisons with other readers, sizes and alternative tolerances are exploratory. A low model regret is not a test of relevance.
