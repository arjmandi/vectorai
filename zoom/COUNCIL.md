# Can we choose the right early forecast without knowing the answer?

[Perfect-information limit](evidence/CREST.md) · [Frozen predictions](VELOCITY-RULES.md) · [Actual service and grades](evidence/HORIZON.md)

The [ideal selector](CREST.md) found an early answer matching the full model at layer 12 on 808 of 1,552 questions and by layer 24 on 1,418. The selector could see the future. This study asks what survives when the only observations are the seven current four-letter score vectors and their paid history. A selector can output only a letter someone actually proposed at that depth. Otherwise it must wait. Answers and durations from earlier studies on these development stories are known. This follow-up is exploratory.

## Observation and training order

The seven original readouts are fixed. Earlier fits used the first 48 training stories and penalty selection used the next 11. Use the remaining 59 training stories, which were calibration observations in the earlier study, for two new stages. The first 39 of them fit a score. The last 20 choose a stopping threshold. Neither these data nor the resulting operating points inherit a calibration guarantee. The development stories remain separate. Use the exact same 86 stories, 1,552 questions and 873 difficult questions. Honor question order, no sharing of question observations, first letter on an exact tie and the original projection as a fallback.

First lock the training examples with numerical receipts, verify the original seven offers, then fit, choose and seal all settings. Open the development trajectories for this analysis only after choices are fixed. Verify the input checksums and all original counts again. Store no individual questions, grades, forecasts, paths or trained parameters in the repository. Publish prices, objective values and grouped results.

## Four letters and a field

Use two distinct training targets, the original final letter and the human choice. At a paid layer, each of the seven forecasts supplies four centered scores. Divide by the root mean squared centered magnitude for that readout at that depth on the 39 fitting stories. For each of the four possible letters record the scaled score, its difference from the largest score for the other three letters, and whether it is the readout's first-place choice. Also give each letter its own intercept to handle a systematic preference for one option. Center every feature across the four letters in the same example.

The primary model changes a four-letter probability distribution as successive layers are observed. Start uniform. For one unit after each observation use the [probability equation](THEORY.md#780-learning-a-causal-path-of-opinions) with a utility given by a linear combination of current features and their changes since the last observation. At the first stage use zero change. Fit by mean negative log likelihood over questions and all eight depths plus half the mean over depths of 0.01 times the squared coefficient norm. Use double precision, L-BFGS with at most 500 iterations, a gradient tolerance of $10^{-8}$ and a relative objective tolerance of $10^{-13}$. No retraining on validation. The forecast must choose among the letters that have a vote at this stage. Use its log-odds against all the other letters, including those without a vote, as the stopping score.

Controls use the identical recipe with (i) no change term, and (ii) an independent fit at each layer with just the current features. A third control averages the seven centered unit-scale score vectors with no supervision, restricting the decision and measuring confidence the same way. Also give each original forecast a separate policy with its original standardized gap. All depth-specific predictors and votes may use the current and previous scores only. Verify this by perturbing every later input. Test the integrated solution against numerical integration and the explicit cumulative sum.

## Selection

Use the same threshold from the first eligible test until the end. Try starting at each of the eight possible early layers. For each start compare every distinct threshold in the validation set, accepting equality, plus never and always. Always use layer 36 as fallback. A policy which never tests costs exactly the full native path. If testing is enabled, always charge for the actual observations required even when a score was below the threshold. Give the primary field and the three controls all seven sets of scores, counting the common tile once. Earlier layers needed for history or accumulated scores must be bought. Direct and independent readers can defer the first decision. Count dense projections, forecast and scoring multiply-adds. Count the full native vocabulary on fallback. No elapsed speed claim follows from arithmetic.

Choose three operating points for every reader.

- **Teacher.** Minimize paid arithmetic under at most 0.5% differences on validation. Then prefer more matches, an earlier starting point and the higher cutoff. On development ask for within 1% in the sample overall, independently of the preceding calibration theorem.
- **Human.** Minimize arithmetic subject to both accuracy and difficult accuracy no more than half a point below native on validation. Break ties by more correct overall, then more correct on difficult, then the previous order. Require no more than one point loss in each development measure.
- **Half.** Require at most half the arithmetic on validation. Prefer greater accuracy, then more difficult correct, then more agreement, then lower cost, earlier start and the higher threshold. Report the actual development cost even when it exceeds half.

The primary pair is the probability field fitted to final letters for the first goal and the same field fitted to human answers for the other two. Evaluate both fits on all three. No selection using the development results. Also report validation-selected best policies across all families.

## Test

For each method retain its eight fixed-depth votes as comparisons, paying only the cost needed for the final vote, and the 58 earlier fixed choices. Include every fixed competitor in the convex combination maximizing same-letter rate, overall accuracy or difficult accuracy at or below the selected arithmetic bill. Recompute the benchmark within each of 5,000 paired story resamples, using seed 38173. Report 95% descriptive intervals for the three primary comparisons against the best fixed competitors, the native answer accuracy and its difficult subset. Provide individual controls, stage counts, the earliest achievable matches with all forecasts, and how often the actual selector could identify these. Test the equations, accounting, routing, saved choices and paired resampling independently. A successful twofold claim requires a separate timed study and a fresh evaluation.

The larger purpose is to learn whether feedback about a score's movement makes it possible to recognize a correct forecast before all the layers have run. It is also possible that a fixed exit is enough, or that even the union's theoretical opportunity cannot be recognized from the visible scores.
