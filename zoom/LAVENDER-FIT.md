# Decide what complete-group success should cost

[Question](LAVENDER.md) · [Observations](src/lavender.py) · [Calibration](results/lavender_dev_scores.csv) · [Test measurements](results/lavender_test_scores.csv)

The two smaller readers disagree on 9,108 of 28,960 individual test request and width combinations including the blank view. We aligned prompt addresses after reversing the sort by token sequence. Rebuilt 64 supervised DAISY rules and the final raw score. Checked every top prediction against its stored version. The two other channels are the selected MYRTLE scores, checked against their original hashes. Freeze this plan before fitting any new combination.

## Information and comparisons

Center every three-way score within its own label set. Compress the 67 outputs to six triples for one family of fits. These are ordinary and joint MYRTLE, final raw DAISY and the arithmetic means of DAISY ordinary linear, grouped linear and boosted outputs respectively. Compare six feature choices.

1. Current compressed triples.
2. Current and question-only compressed triples.
3. These plus the first nonempty reading and preceding different reading.
4. Instead of the two historical readings add all pairwise within-label products of current compressed signals, after a bounded transformation.
5. Current full 67 triples.
6. All 67 plus their question-only triples.

Include visible word count divided by 224. No screen number. No later screen. Standardize using the fitting rows only. Include a separate direct control for each individual network (both adapters separately and DAISY alone, using the current and question-only signal). Never treat the intercept as a feature selected by an answer. Verify no decision changes on an unchanged screen and that replacing all later measurements leaves earlier decisions identical.

## Calibration

Cross-fit the small models in five folds of the 115 development passages, using seed 190482 for ordering and round-robin fold assignment. Fit on all three nonempty-width budgets, including any screen that itself has no passage. No blank-budget training. For each fitted candidate collect its scores on the complementary fold, preserving all rows. Train every candidate again on the entire 1,110 examples, with no test calibration. The cross-fit selects rules only. It is not independent evaluation because the underlying checkpoint choices have used the same development sample.

Fit ordinary three-class cross-entropy with ridge penalty $\rho\lVert W\rVert_F^2/2$ on the unaveraged parameter matrix and $\rho=0.01,0.1,1$. Exclude the intercept from the penalty. Keep this as the warm start. In additional fits subtract $\lambda$ times average expected success under independent softmax decisions with temperature 0.6. For each width in each group success requires **all** the annotated versions correct. Keep unsupported responses as automatic failures for product scoring and exclude their log losses. Compare $\lambda=0.5,2$ with the identical reward placed on individual decisions and with groups randomly permuted within each width. Optimize by deterministic limited-memory BFGS with analytic gradients. Record convergence and verify gradients on explicit toy groups. This objective is not convex. No claim of global optimality.

Add an ordinary boosted competitor with 12 leaves, 36 minimum examples per leaf, 0.05 learning rate, 2 L2 penalty and 32 or 96 rounds. Give it all six choices. Add closed-form least-squares fitting on standardized signals with the same three penalty levels. Give no edit features to any of these readers. For each full calibration predict all screens in the test set. As a sensitivity control, allow every method to keep its first nonempty verdict at every later screen.

## Choice and inference

On cross-fitted predictions, rank by mean group counts at the three nonempty budgets, worst such count, total correct individuals and earlier enumeration. Lock the best ordinary combination, the best coupled combination, one choice for each input family and the strongest single-network and regrouped controls. The main scientific comparison is the coupled choice against the complete ordinary competition at each width, including the individual reward and calibration methods. The second test is whether the ordinary ensemble beats all previous readers. Report any effect that can be achieved by keeping the early answer. Include 10,000 paired passage draws, full group and quartet reports, edit pairs and individual accuracy, survival of responses across the three widths and the blank baseline. Keep the primary and retrospective strongest comparison distinct.
