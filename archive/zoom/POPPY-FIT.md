# Decide what counts as an improvement before reading development grades

[Motivation](POPPY.md) · [Observations](POPPY-FIELD.md) · [Earlier ceilings](PEONY.md) · [Acceptance tests](GOALS-UPDATE.md)

All input computations are independent of new answer grades. The label-free test features are being acquired, the first development replies are available, and no new fitting outcomes have been observed. The earlier reference-access diagnosis covered 222 source policies. This common comparison has **220**, dropping two sentence closure diagnostics that were never on the development menu. Retain the same reader and questions, all 480 for fitting and selection and all 1,800 for exploratory evaluation. Do not compare the two policy sets as if they were identical.

## What to fit

Within each question and allowance use one row per distinct display. Preserve the number of earlier policies proposing each candidate and 220 proposal flags, one per parent choice. Training labels are that display's actual answer F1 and literal quotation hit. Give each question and width equal total training weight. Independently fit to absolute scores and to centered scores after subtracting the average of all distinct displays for that question and width. Evaluate the equally weighted average of the two also. Their difference in intercept alone cannot change a choice within a width. Apply identical reconstruction and decoding to both targets.

Use the nine feature sets below in the stated order. Each entry includes local features. The vote includes the three uncalibrated answer distributions, source similarity and distance statistics.

1. Local.
2. Vote.
3. Bins uses Vote and direct threshold summaries.
4. Slope uses Vote and the derivatives and cross moments.
5. Tilt uses Slope and finite displacements.
6. Step uses Bins and direct messages across compatible levels.
7. Walk uses Step and its stationary responses.
8. Combined uses all blocks.
9. Shuffle uses Step and a shared within-question, within-width pseudorandom permutation of the columns added to Step in Combined. This changes their assignment to displays without adding or removing values. It cannot be selected as the new method.

Use deterministic LightGBM squared loss, learning rate 0.05, 11 leaves, maximum depth four, minimum 32 observations per leaf, L2 penalty two, 63 bins, 192 rounds, with the value at 96 rounds as a second choice. No early stopping. Fit all four held-out folds of four books, assigning the earlier development books by input ordinal modulo four. Use only the other 12 books for each fit. Refit on all 16 for application to the 60 evaluation books. No earlier or later labels from the same evaluation book may enter training. Never use a book ID, question ID, target phrase, reference answer or previous answer-key analysis as input. Preserve the previous paths and measurements.

## Decisions and cost

For each feature set, number of rounds and output representation (absolute, centered, equal mixture), score each display by its predicted answer F1 plus 0, 0.1, 0.35 or 1 times predicted source hit. Also use the source prediction alone. Keep scores unclipped. Maximize the sum over three levels with the nesting constraint and solve again without it. Resolve exact ties by the earliest node at the final level, then the earliest compatible preceding node, recursively. Add six uncalibrated rules using expected F1 or exact agreement under uniform displays, policy frequencies or uniform distinct normalized answers, each with and without nesting. Retain all 220 earlier choices. This gives 772 total policies. All new choices refer to an actual physical display and its own response. The planner can inspect all widths first. It cannot give any additional hidden passage to the generator.

The common information charge is every alternative prompt required to make the decisions. Give learned controls the same inventory and loads. Record the number of actual distinct reads per request, including the empty evidence computation. Single fixed earlier choices still need only their own original reads when deployed alone. Report the realized acquisition costs of the old offline runs and the development read. No claim of inexpensive serving may be based on this study.

## Selection and comparisons

The direct set consists of Local, Vote, Bins and Step, each including independent policies, plus the 12 uncalibrated and 220 earlier controls. Slope, Tilt, Walk and Combined are candidate field choices. Compute the best direct comparison for each of the six metric-width combinations on the pooled held-out predictions of the 16 books.

- Choose **one nested field method** maximizing the smallest of the six differences from those direct maxima, with both F1 and hit expressed in percentage points. Break ties by average gain then list order. This joint result takes precedence.
- Choose one nested answer specialist by the same rule using the three F1 differences alone, and one nested evidence specialist using the three source differences alone. Record analogous direct selections. Show the matched direct comparison, a matched version without the field, its shuffled control, the same scores with independent decisions, and the strongest uncalibrated choices. Never substitute a specialist for the joint test.
- Freeze choices and all evaluation addresses before grading. Report actual F1, exact answers, complete physical phrases, earlier words lost, falls in F1 and changes to a polarity cue. Recheck all older response and phrase totals on these 60 books. Compare with every other graded option, the direct set (including the independent plans), direct with nesting, the previously observed fixed source policies, and the selected comparators. Reselect the best in each of 10,000 paired whole-book draws, reporting pointwise 95% limits and a Bonferroni check across the three allowances and mean for each metric. Give a stricter eight-outcome check for a joint claim.

A favorable comparison with earlier displays alone shows the value of more observations, subject to the large extra bill. Giving two predictors different information does not demonstrate an advantage for solving the differential equation. Even a clean gain on these familiar books needs independent replication and meaning checks.
