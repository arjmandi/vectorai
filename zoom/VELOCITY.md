# Can we read the answer before the last layers?

The cost of a new question remains high even with a [perfect memory of the story](evidence/PREFIX.md). Start with the uncompressed story and its original language model. Can a much smaller function of the observed trajectory tell us where the answer is going? If it can, we can stop reading sooner. The first outcome is a choice among four letters. This experiment makes no claim about stopping during a long generation.

## Science

Treat the four centered logits as a path indexed by transformer depth. At a stopping point, use the actual last hidden state and how it changed over the preceding few layers. Estimate the remaining changes in logits. Compare against direct prediction of final scores and the model's own intermediate readout. A particularly important control predicts the total change using exactly the same inputs and regularization. With squared loss and a common linear fit, summing predicted increments has a closed form. The equivalence test tells us when there is no separate gain from fitting a differential equation.

A second question is whether a favorable local confidence estimate justifies stopping at one of many possible depths. The risk to control is the chance of returning a different letter from the full model. To protect against optional stopping, retain the maximum confidence of **any wrong early answer** in each completed calibration run. Keep both sets of questions on a story together. Compare a single confidence threshold, using less confidence at deeper layers, and an unconditional fixed depth. Show any loss in actual labeled accuracy too. Agreement with the teacher alone cannot establish that the answer is correct.

## Architecture

Only the last position of the question is scored. A new small readout never accesses a future layer or the rest of the batch. The teacher gets exactly the same document, query positions, model and readout. Give the four-letter shortcut to the controls as well. If the reader needs another block, keep computing on the true states. The forecast never overwrites the state later used by the full computation.

The [tuned lens](https://arxiv.org/abs/2303.08112) uses a learned affine map to recover later predictions. [SimLens](https://arxiv.org/abs/2507.17618) continues through the remaining layers on two tokens. We include the latter type of comparison separately in [the earlier training protocol](MATCH-TRIAL.md). [CALM](https://arxiv.org/abs/2207.07061) and [conformal risk control](https://arxiv.org/abs/2208.02814) illustrate why the decision to stop needs calibration. The [hierarchical quantile](https://arxiv.org/abs/2306.06342) used in [§497](THEORY.md#497-calibrate-a-variable-stopping-rule-by-work) treats each source as one unit. The [recent early exit study](https://arxiv.org/abs/2603.23701) gives reason to doubt large gains on a small modern model.

## Engineering

Record last-position states on training requests, in a separate run. Hold the full prefix constant. Do not retain source states in the released materials. Use the training collection alone to set depths and thresholds, and decide the evaluation design before any development trajectory or grade can influence it. Keep thresholds derived for each representation separate. A predictor trained on a full cache might see different trajectories after the story is rewritten.

Report the cost of the new fit, its training data, stored weights, actual per-request work and time, and the complete distribution of stops. A replay of stored states estimates work and fidelity. An actual service must also pay for reading out confidence, deciding whether to stop and synchronizing the device. Compare against the fastest alternative at comparable accuracy and against the original full service. A speedup from reducing one projection or using different precision is available to other methods as well.
