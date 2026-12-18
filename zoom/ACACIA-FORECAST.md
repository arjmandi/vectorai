# Can we predict the probability that a display contains the quotation?

[Input census](evidence/ACACIA-INPUTS.md) · [Correction rule](ACACIA-FLOW.md) · [Earlier interval model](SYCAMORE-FIT.md) · [Book protocol](GUTEN.md)

**Exploratory analysis before any new fits.** Use the 16 development books to calibrate a display probability and choose its parameters. Some upstream programs already used these books. Only held-book forecasts within this panel are used to choose between calibrators. All 60 familiar comparison books remain excluded from fitting and selection.

## Same information for direct and corrected models

Use the union of offers specified in [the input plan](ACACIA-INPUTS.md). Use one row per distinct display per question, giving the original question unit total weight. Extract these features without a mark.

- Include word and sentence counts, protected and partial sentences, cues, run lengths, number of pieces, physical concentration, overlap with the question's content words, containment counts and the proportion of distinct substring outcomes in which this view succeeds. Provide the frequency of each outcome over the menu as a diagnostic feature only. Uniform weighting of distinct observable outcomes is not a prior frequency of real quotations.
- For each view measure agreement with all original offers at each of the three declared widths, separately for both reader families. Include word intersection, fraction of each side covered, equality, containment in either direction and overlap over union. Include within-reader contrasts for literal versus extended labels and attention-based copying versus the alternatives. Weight by actual proposals within each group. Do not select or reweight them by their previous test scores.
- For each of the earlier sixteen regional probability models, compute the mass of all intervals fully displayed and the mass with any overlap. Count each proposed interval once. Use the original regional temperature without extra smoothing. Raw controls include the prior model and the three copy-based models using gentle, field and exact training. Also use an untrained equal average of these four probabilities.

## Which forecasters?

Keep the five raw controls. For learned methods use all the inputs above. Fit ridge regression with penalties 0.01 and 0.1, and logistic regression with penalties 0.001 and 0.01. Features have training-weighted mean zero and variance one where nonconstant. Use an unpenalized intercept. Minimize weighted mean loss, using half squared loss or logistic loss, plus half the penalty times squared coefficient norm. Clip ridge outputs to the unit interval. Use deterministic LightGBM binary fits after 64 and 160 trees with learning rate 0.05, 12 leaves, minimum 128 rows per leaf, L2 penalty 2, one thread and seed 860233. Normalize row weights to mean one for the tree fit. Include an untrained mean of all six fitted predictions. Give empty views probability zero for every method, including direct controls.

Split the development books into four folds by position modulo four. Fit on twelve books and evaluate the other four. Select a single raw model for the correction experiment by lowest mean squared probability error across questions in these held-book predictions. Prefer original enumeration order on an exact tie. Retain all twelve forecasters as direct competitors. Refit on all sixteen development books. Freeze the raw estimates for every comparison question before opening the new target masks. Any prior designated outcome, including missing targets or no relevant excerpt, keeps its place in the denominator.

All forecasts are quantized on the common grid, with rounding applied after forming any average. Test forecasts are *functions* of the source and question. A saved forecast in this study is a receipt, never free persistent memory for a speed claim.
