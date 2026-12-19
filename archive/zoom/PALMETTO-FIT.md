# Can an ordered interaction outperform its direct controls?

[Scientific question](PALMETTO.md) · [Earlier score construction](LAVENDER-FIT.md) · [New English readers](LOBELIA-FIT.md) · [Matching inputs](evidence/BALSAM.md)

This is a fixed follow-up. We have seen prior comparator results, development scores for the English readers and no new scores for any combined estimator.

## Observations

Retain the six [centered streams](src/lavender.py) with the two canonical first readers, then add all five individual English readers. Use no other features except number of words visible divided by 224. No group, cue, reference, book or answer annotation is included. For the fitted methods take two coordinates from each score triple by subtracting the unknown score from yes and no. Divide each coordinate by its root mean square over all four visible states of the fitting questions, with a floor of $10^{-6}$. The **bounded** version applies tanh after that division. The **raw** version leaves it as is. Append the word fraction afterward in both cases. This gives 23 coordinates.

Use the same [five folds by source passage](src/lavender_fit.py) for every comparison on development. Compute every scaling and fit again inside a fold. All prediction records include the question-only output. Fit the three reading levels, each with equal weight including repeated displays, using the current examples from the other four folds. Keep unsupported entries in development selection and test grading with zero credit. No unsupported answer contributes to supervised fitting. Fit on all 1,110 development requests for test predictions. No test annotation enters a model choice or prediction. Save the complete predictions with opaque digests before grading.

## Seven feature sets

Let $x_t$ be the current measurement, $H_t$ the [history](src/lavender.py) with current, question, first nonempty and most recent preceding distinct observation. Missing earlier observations use the question. On a repeated view take exactly the same observation as before, with no second update. Put $B_t=\sum_{s=1}^{t} x_{s-1}x_s^\top$ over **actual distinct transitions**, starting with the question at index zero.

- Current observation only.
- History $H_t$.
- History plus all upper triangular products at the current position, including squares.
- History plus the strict upper triangle of $B_t+B_t^\top$.
- History plus **all** entries of $B_t$.
- History plus all the entries of the latest distinct transition alone (zero at the question).
- **Primary** history plus the strict upper triangle of $B_t-B_t^\top$. This is twice signed area. Verify against direct piecewise integration. The full matrix method can realize these exact interactions as a linear map.

Independently standardize each predictor column on the three fitting levels to zero mean and unit population standard deviation. Leave constant columns centered at zero with divisor one. Use the same procedures for all feature sets.

1. Ridge least squares on three one-hot responses with an unpenalized intercept and penalty per observation 0.1, 1, 10 or 100.
2. Multinomial logistic regression with free intercept and penalties 0.1, 1 or 10. Keep the ordinary fit. From the same initial result also fit the [earlier all-members reward](src/lavender_fit.py) with multiplier 2, both for real groups and for the paired shuffled-group control. Use the same solver, gradients, maximum steps and temperature as earlier. Log termination and any iteration cap.
3. The earlier deterministic [multiclass trees](src/lavender_fit.py) after 32 and 96 rounds. Use the ordinary label objective.

Also include an unrestricted quadratic ridge comparator on the 92 history coordinates per transformation. Use the kernel $h + h^2$ where $h=H H'^\top/92$ on standardized history columns, centering the whole kernel on the fitting observations to free the intercept. Fit with per-observation penalties 0.001, 0.01, 0.1 and 1. This spans all linear and quadratic history terms, including the ordered area on these three views when the source has distinct observations. Ensure that the actual observation count is recoverable from the history at each state or correct this containment claim before fitting. Check the kernel against the explicit polynomial map on small arrays.

## Selection

Before testing, report the best development choices by eligible set. Include (a) the area family, our primary, (b) each other family, (c) all non-area alternatives and (d) a secondary area model using only ordinary fitting procedures. Include untrained individual and equal-weight mean logits over the five, the earlier six and all eleven as direct controls. Select by the greatest worst difference in complete groups among the three levels relative to the strongest non-area method at each level, then greatest total complete groups, then individual correct, then earlier position in the declared enumeration. Keep all test-time settings. No winning setting can retrospectively replace a selected one.

Check independence by permuting the request dimension and by changing the future observations. A repeat is a strict identity at every stage. Report the cost and outcome of the richer reading procedure separately from the wall-clock task. Using eleven score streams here deliberately studies accuracy.
