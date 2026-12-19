# Can we predict where a supporting phrase begins and ends?

[Target](GUTEN.md) · [Frozen initial retrieval](GUTEN-RANK.md) · [Quotation solver](GUTEN-WINDOWS.md)

The system sees one book and a new question. It has no answer. A neural reader may find a short name and still miss the surrounding words required by the question. Use the fitting books to model where the **complete marked phrase** might lie in relation to that name. Measure how well we can focus before enforcing nesting. Then use exactly the same predictions to measure how much the solution of the field helps. The four widths in an earlier chapter experiment have no bearing on the three fixed widths here.

## Available information

A neighborhood has a disjoint core and a small border. A book supplies a fixed set of 32 of them from the initial search. All alternatives can use every initial score, original word address and unmarked source. Distinguish the following levels.

- The first level buys no joint neural processing. It sees only the initial observations, including the dense ranking of the book.
- At the second level run the answer model on the first $k$ neighborhoods of the fixed order. Only these $k$ answers are available. Evaluate $k=1,2,4,8,16,32$ and charge the actual model positions. Features used in making any early decision must be independent of answers after the prefix.
- At the last level allow the full 32 answer observations and all three rerankings. Count every neural call and every repeated question token. The full-passage control observes only the original twenty candidates. Give its signal an explicit absence indicator elsewhere.

Use training to study conditional errors and calibrate predictors. A possible ground-truth location in one core need not be the only global match. For every candidate and subject allow all matches in training and count at most one hit on any screen. An alternative reference at the same or another address still counts. Never treat a missing phrase as a successful prediction.

## Separate contributions

1. **Find an address.** Compare maximum retrieval scores, maximum neural scores, a model trained to predict a match in the core and direct prediction of successful display at a center. Include forecasts without the field, without answer coordinates, and with no paid reading. Keep a strong direct control which can exploit the same inputs as the progressive model.
2. **Predict the necessary context.** Use the relative positions of supporting phrases in training to distribute weights around plausible answers. The weights can be estimates of utility. They need not be calibrated probabilities. Include a point mass at each predicted address as a control. Compare actual containment to numerical gains.
3. **Choose the view.** The same set of plausible intervals drives independent maxima, two greedy orders and the optimal nested calculation. The direct competitor must also produce nested excerpts. Report independent rankings and any lost words separately. At test time show every error, including failures caused by an early mistake in retrieval.
4. **Allocate later reads.** Compare a decision about reading more with fixed budgets and a hindsight mixture at the same mean work. Use only a prefix available before making that decision. Also report profiling and model costs. Replaying a subset of a full batch can establish the number of inputs saved, but cannot establish a faster service.

The details of the estimation, finite menu, tie rules and audit will be fixed after the training exploration and before validation. Only training data may inform the menu. Validation selects without access to the test grades. Keep a digest of every test display before opening the corresponding grades. Evaluate the original full 3,000-question zero-shot retrieval question last.
