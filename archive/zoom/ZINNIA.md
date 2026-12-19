# Can we check only the parts that could change the winner?

[Question and prices](CROCUS.md) · [Strong direct controls](CROCUS-ORDERS.md) · [Physical checks](results/crocus_exact.csv)

The earlier direct whole-screen policies already need fewer than twice the minimum number of perfect multi-excerpt answers. They also cost more words than checking one excerpt at a time. This exploratory follow-up asks where the remaining cost comes from. Keep every question and all five comparisons. Give no verifier any information except the physical runs requested. Return one bit. Preserve the 224 distinct-position cap per call, load repeated words again on later calls and forbid an occurrence across an excerpt boundary. No hidden marked passage or question-specific ground truth at planning time.

## Permitted decisions

After each reply retain the exact transcript constraints. Use every single-interval forecast atom with the same weights as before. Remove incompatible atoms using actual earlier replies only. A compatible occurrence need not be unique. For logical deductions permit *every* set of occurrences even when none of the predicted single locations agrees with the replies. In that case use the previous uniform six-screen policy. Stop only when all three signed differences are determined.

Always allow the six adjusted screens from CROCUS. Add three further families of questions.

* Ask about one maximal piece of a still relevant screen.
* Intersect two or more still relevant screens, preserving every physical intersection as an independent interval. A positive answer can prove simultaneous hits. Include every such intersection and its individual pieces.
* For each unresolved difference take only those pieces on either side not contained in any one piece of the other side. When one side is known, use the other side alone. Ask whether **any** of these pieces contains a complete occurrence. A negative answer can establish equality without revealing either hit. Include unions across differences subject to the same cap.

Discard equivalent frontiers, previously disproved pieces and forced questions. Compare the complete menu with individual pieces plus the screens, each further family added alone to that menu, and the previous whole-screen reader. Do not select one using observed costs.

## Planning

Solve the remaining six-screen problem exactly by backward induction for each price at every current history. Score each expanded question by its immediate price and the optimal remaining **six-screen** cost on both branches. Use the original unnormalized predicted weights throughout that decision, including for comparison to the best screen. Prefer that screen on an exact primary tie. Order the other questions by their immediate price, union size, piece count and ordered frontier. Break within-screen ties as before by total charge across feasible screen vectors and then index. Record separately a policy permitted to deviate from the six-screen rule on the first step alone. The main rule replans with the full menu after every observation. Check the expected cost inequality and actual transcript sufficiency independently. Report the cost of constructing these plans even if the price in words falls.

## Comparison

Optimize calls, words and words plus 64 per call separately and disclose the other realized prices. Words and the combined price are the outstanding questions. Report calls even though a twofold reduction against the strongest comparator is already ruled out. Check the earlier lower bounds and decisions. Compare with **all** earlier measured single-interval and multi-excerpt choices, including the 720 orders and the adaptive six-screen policy. Compare as well with the new ablations and first-step-only control. Recompute the best cost within each of 10,000 paired whole-book draws, preserving both the 1,800 primary comparisons and the four secondary comparisons separately. Report pointwise and three-price simultaneous intervals. A smaller word bill in this experiment cannot establish faster inference.
