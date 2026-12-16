# Decide when an answer can leave the model

[Model and observations](VELOCITY-TRAIN.md) · [Validity of the gate](THEORY.md#589-charge-the-held-out-story-for-actual-early-exits)

Use only the completed training trajectories for fitting, tuning and calibration. Require exactly 118 stories in the declared order. The target is the four-logit prediction of the same model with **the full passage and all layers**, including the original projection. Training does not require the human answer labels.

## Predicting the terminal scores

Read the last-position states at layers 12, 16, 20, 24, 28, 30, 32 and 34. Use float16 normalized coordinates from the recording. Every learned predictor is an affine four-column readout fitted by squared loss on the first 48 stories. Center the four outputs of each request. Center each block of training inputs by its column mean and scale it so its average squared row norm equals the reciprocal of the number of blocks. Use a constant unpenalized intercept. Choose among ridge penalties 0.001, 0.01, 0.1, 1 and 10 by the smallest mean squared logit error over the next eleven stories. Prefer the larger penalty on an exact tie. Select separately by depth and method.

- **Raw.** Use the current four scores, from the original output weights at the current depth, without any fitting.
- **History.** Predict the remaining change from all four centered readouts through the current depth. Include the current scores in this history.
- **State.** Predict final logits from today's state alone. Also test a separate fit that predicts only the remaining change.
- **Pair.** Predict the remaining change from today's state and the state four layers earlier, with separate scaling.
- **Change.** Predict the remaining change from today's state and its difference from four layers earlier. This is the primary proposal. Also try this representation without adding today's logits and compare with fitting all future increments separately. Use the algebraically collapsed version at service. Only the penalty and choice of regressors can distinguish some of these approaches in exact arithmetic.

For the comparison with fitting individual increments, use the primary forecast with its selected penalties, check equality on tuning inputs and report the maximum numerical gap. Compile a change-based predictor into coefficients on two observed states. Do not treat the number of intermediate steps in an analytically integrated linear fit as extra computation that the comparison must pay for.

## Confidence and stopping

Use the fitted winning margin divided by the root mean squared **centered logit error** on the eleven tuning stories, floored at 0.001. At each depth take the largest confidence of a wrong choice on each question so far, preserving all earlier opportunities. For calibration store the maximum over the entire set of eligible early stops as in §589. Use deterministic first-index tie breaking for the possible letters and conservative comparison at threshold ties.

Reserve the last 59 training stories for calibration. The normal target is a 1% probability of returning a different letter from the full model on a uniformly weighted new story and then a uniformly weighted question. Also show 2%, 5% and 10% as sensitivity checks. Compare at each target:

1. Reserve a whole new story as in §497, a conservative control.
2. Maintain the exact cumulative account for each incoming story using accepted answers only. Start with a minimum reserve equal to the integer part of **half** the maximum permitted number of early answers. This is primary. Also try no reserve and reserving the whole feasible count. Respect arrival order within each story.
3. For one offered depth at a time, try the optimal queued decision of §591, with savings equal to the remaining dense work. Count the new words through the selected stop and include the readouts. This policy has access to other confidence scores at the same depth. A comparison of these decisions to a sequential one measures a difference in the service contract too.

Compute costs on the observed request lengths. Charge the four-letter readout as a tile of 64 vocabulary entries. Count the small learned maps and the full reference projection on fallback. Compare with offering the same limited projection at full depth and disclose any changed predictions. Report fixed-depth results and the best achievable mixtures of those fixed schedules on the evaluation questions as hindsight comparators. Show theoretical limits from the exposure constraint and the earliest available stop. Do not use any of the latter comparisons to change the decision rules.

## Check the claims separately

The arithmetic comparison measures projections, feed-forward layers and eligible attention products. Exclude elementary operations and memory transfers. The full prefix is already stored. Model fitting, the cost of generating its training data, and end-to-end timing have separate accounts. Evaluate the original and compact heads' letter choices, actual grades and hard subset on a separately frozen development experiment. A calibration result relative to the original model cannot guarantee that it is right.

For the coverage check use equal story weights. Report individual-request weighting separately. Compare the observed lengths, final margin distributions and error rates on tuning, calibration and development as a diagnostic of transfer. The exchangeability assumption used by the theorem cannot be inferred from good agreement of empirical summaries. There is no simultaneous guarantee across chosen policies or across levels of risk.
