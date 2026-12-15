# Fit word estimates before selecting a reader

This document fixes the estimators for [the new articles](LADDER.md). The decision unit is one space-delimited word. Its label can include several evaluation tokens. Use the same architecture and fixed training schedule throughout, five epochs over the 1,792 earlier training papers, seed 1401. Shuffle blocks and randomly permute local minibatches of similar lengths. Standardize from every fifth position of the first ten training blocks with a floor on the standard deviation. Learn four supervised outputs per scale. The outputs in order are matched tokens, a positive match, success for a pair, and count of mentions. Divide counts by the number of evaluation tokens in a word (minimum one) before training and undo this transformation when reading. Use average sigmoid cross entropy with weights 1, 0.5, 1, 0.25 respectively. Do not select epochs based on outcomes.

| Model | Frozen observations added to layout, lexical and local signals | Supervision | Between repeated words |
| --- | --- | --- | --- |
| hard, soft, shap, near | None | Conventional alignment, diffuse alignment, uniform derivative, focused derivative respectively | None |
| context | Projected state and affinities | Diffuse | None |
| attention | Same and attention mass | Diffuse | None |
| effect | Same state and deletion displacement | Diffuse | None |
| rich | State, mass and displacement | Diffuse | None |
| rich_hard, rich_shap, rich_near | All | Other three as above | None |
| pool | All | Diffuse | Uniform |
| flow | All | Diffuse | Predicted weight |
| scramble | All | Diffuse | Predicted weight with randomly permuted group addresses, fixed per document |

All estimators use four local residual convolutions of width 64, dilations 1, 2, 4 and 8. After the second convolution, apply a 24-channel projection and pointwise residual. For repeated-word exchange solve the equation dZ/dt = (P - I)Z to t = 1 with P the within-concept weighted average. Compute P once. Use constant positive weights or a learned scalar in the range [exp(-3),exp(3)] at each word. Hold observed states and weights fixed for the duration of this solve. Local controls apply a residual of equal width with P = I. Group identity and supervision are separate interventions. The direct weighted average in the exact solution and one message passing layer with a residual are identical. A difference relative to a local estimator cannot establish an advantage over that layer.

Select path parameters and any mixtures on earlier selection papers. Check the effect of replacing supervision and each direct competitor under both common and separately selected readouts. Freeze the choice before unlocking any new-panel targets. Train no model using those targets.
