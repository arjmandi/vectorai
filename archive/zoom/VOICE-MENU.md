# Can we plan the long view first?

[Representation](VOICE.md) · [Fitting](VOICE-FIT.md) · [Balanced probabilities](THEORY.md#746-which-changes-in-a-books-retrieval-scores-should-cost-nothing) · [Batch bound](THEORY.md#747-what-a-round-of-simultaneous-changes-guarantees)

## Two decisions to test

**Which world does a chapter have to compete in?** Each chapter has one predicted account, so the set of correct destinations contains each chapter once. Compute a matrix of positive probabilities with both marginals equal to one. It corrects for generally popular descriptions and generally popular displays. Alternatively normalize only within the column of each display. This direct control still compares the display with all predicted descriptions. A third, cheaper score uses just the correct description.

**When should we commit to a short passage?** With forward planning, each chapter spends 64, then 144, then 256 words. Each addition remains in view. With backward planning, spend 256 first. Then build a new 144-word view from those same units, then 64 from the 144. This preserves the same nesting in the final display. It can restrict the quality of the smallest view. Independently restarting at every width is a control with no such guarantee.

## Exact choice rule

Combine two estimates of how each account would match each display. The lexical score uses the same weighted vocabulary and normalization as [the previous comparison](DISTINCTION-MENU.md). The embedding score uses the learned direction of an account against a weighted sum $v$ of displayed BGE unit vectors. Each has mass equal to its whitespace length to the power 0.75. Scale the dot product by $48/\sqrt{0.25+\|v\|^2}$. The mixing coefficient is the share of the embedding score. No human description enters these scores at display time.

During a round, each chapter can add one allowed unit. Simultaneously consider all additions that fit their respective chapters. Let $p$ be the current probability column for that display, $h$ the vector of score changes if the proposed unit is added to it, and $j$ its correct account. The proposed competition credit is
$$
 h_j-\log \sum_i p_i e^{h_i}.
$$
With balancing it is the column's share of a lower estimate for the entire round. With direct column normalization it is the exact change in log probability of the correct account for this display alone. Include the derivative with probabilities held at their old values. Also include the change of just the correct score, the initial ranking with uniform probabilities, and no competition credit. Where relevant, verify the bounds on total changes before mixing in other forecasts.

Divide each competition credit by the unit's whitespace cost plus four raised to the power 0.75. Standardize across units still available in the chapter before filtering by the remaining capacity. For reading credit, standardize the original specialist score and the adjusted word forecast for the current width within the whole chapter, then take their mean. Add the weighted standardized competition credit. Take the highest score among units that fit, preferring earlier addresses on ties. Commit all choices in that round together. Stop when no addition is feasible. Finally put the excerpts back in source order.

## Choosing once on validation

For each of forward and backward planning, an embedding share of 0.5 or 1, and a competition weight of 0.5 or 1, score one balanced writer and the otherwise identical direct column writer. Add the eight direct versions using only the correct description and two reading-only controls. For each of the two groups (eight balanced or eighteen direct) choose the greatest mean identification among methods whose mean ordered overlap is within 0.3 points of the specialist or better. If none qualify, choose the greatest overlap. Break ties with the other score and then earlier menu order. All comparisons are on a scale of 100.

Commit these two choices before writing any new test display. On test also publish the following with the primary settings held fixed where applicable.

- Change the order of the budgets. Restart at each budget. Substitute first derivatives, unbalanced column probabilities, the correct score only, or an unchanging ranking.
- Average the unit vectors by cost or uniformly to predict the description. Drop all BGE scores. Drop the lexical scores. Remove the competition weight. Use only one of the two reading forecasts at a time.
- Reopen the earlier specialist and the earlier validation selections, the earlier high-scoring specialist substitution, the two half-protected writers, the discounted clue writer and the previous score for the correct chapter alone.

Apply the same [paired decision procedure](DISTINCTION.md) and report the [higher bar for semantic zoom](PROTOCOL.md) against the direct validation choice too. For the latter compare both identification and ordered word match at every level and their averages. All comparisons outside the original joint criterion are exploratory. Use one fixed fitting seed and 10,000 paired book resamples. Report any gaps in group stability, how many chapters lose identification, the overlap recovered by discarding earlier words and the actual costs. A correct chapter address is useful in its own right. It cannot certify the faithfulness of an account.
