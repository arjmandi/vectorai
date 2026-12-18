# Can training on differences teach a reader to change its mind?

[Failure on 996 scope edits](evidence/LILAC.md) · [Small model](BLUEBELL.md) · [Larger model](DAISY.md) · [Evaluation contract](GOALS-UPDATE.md)

A large fraction of answers should change after a change in scope. An individual classification loss can reward an answer which is usually right across such versions. It supplies no additional weight for preserving differences. Try a supervised field over the training edits, then remove the graph before inference. **Each deployed answer must be a function of one question and the one visible passage alone.** No competing edits, passage identity, edit type, index, references or reference lengths are supplied. The empty view of that same request is permitted where explicitly charged.

## Scientific hypothesis

For a fixed exposure let $F$ be predicted scores and $Y$ the three answer indicators. Let $P$ map each training row to its mean over the versions of its own training question. Use only labels with a unique match to exactly one candidate after the registered normalization in fitting. Rows outside the vocabulary still count in every outcome. Define $H=I-P$ on those training rows. Give a learner access to the following exposure-specific losses, with one common deployed map across all three exposures.

$$
\|F-Y\|_F^2 + \gamma\|H(F-Y)\|_F^2,\qquad \gamma\in\{0,4\}.
$$

The second term trains the response to change and penalizes unnecessary reversals. It is the Dirichlet energy of the prediction error on disjoint complete graphs. It equals the sum over unordered pairs of errors in the predicted score difference, divided by that group's size. A proof and implementation check will compare this definition with direct pair summation. The graph diffuses the error as $e^{-tH}=P+e^{-t}H$. This is an analytic identity. Graph supervision, numerical integration and the information in a model's features are distinct hypotheses. Include ordinary fitted controls with the same measurements. Include this **same graph supervision** on every forward-only model when testing the value of the directional readouts from BLUEBELL.

## Evaluation decisions

Train only on the training split, with decisions independent by request thereafter. Selection on development uses the average of the three percentages of questions correct on **all available versions**. Tie break by worst width on this outcome, mean individual accuracy, then fixed generation order. Keep the same selected map at all three widths and the empty control. Do not mix in development examples for fitting. A post hoc strongest-alternative calculation must include every tested configuration from the compared family, not only its development winner. The individual accuracy, all-available, complete-four and three original/edit pairing scores use the same denominators as [LILAC](LILAC.md). Include the lenient individual score as a diagnostic only. Account for correct answers lost during expansion. Count each of the 7,240 entries as written, including the 89 open answers. Also report the fraction getting **all widths** right, the group's joint success across all widths, and the number of stays when a scope change required a flip.

Primary test of this **loss** is the development-chosen graph fit against the strongest tested ordinary fit on the same permitted features, with separate results per model and for the forward-only measurements. Also compare the graph fit with the otherwise identical ordinary fit and with the ordinary development winner. Secondary tests of the particular prompts and measurements use both supervision methods as competitors. The 48, 112 and 224 word test outcomes and the mean each need a paired lower bound above zero. The mean contrast uses the average of the strongest alternative at each width in each resample. Apply 10,000 paired whole-passage resamples, with all nested views, edits and answers together, using the LILAC seed. Report ordinary two-sided 95% limits and Bonferroni limits over those four tests. The empty view remains separate. These analyses are exploratory on a corpus previously examined using a different policy. A claimed gain in quoted book answers or in overall service speed would require separate evidence.

## What stays the same in both fits?

Use linear least squares with an unpenalized intercept and ridge on each feature coefficient. Standardize each feature on training data with a small variance floor and scale each conceptual block by the inverse square root of its dimension. Use the same input basis for both losses. Divide the squared loss by the number of usable training exposures. Try ridge costs $0.01,0.1,1$. Use the exact minimizers by a positive-definite solve. Check the derivative of the empirical objective. For additional nonlinear direct baselines fit multiclass gradient-boosted trees on the smaller measurement sets, with up to 96 rounds, also retaining round 32. Test simple uncalibrated decisions as separate baselines. All oracle comparisons use real observed competing policies, never their per-question winner.

[Small-model measurements](BLUEBELL-FIT.md) and [larger-model measurements](DAISY-FIT.md) specify the actual feature menus and comparisons. A score-only transformation which could be computed in closed form by a direct method confers no separate advantage over that direct computation.
