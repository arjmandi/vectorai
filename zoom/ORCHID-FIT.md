# Can model-generated numerical fields improve three nested summaries?

[Field and questions](ORCHID.md) · [Earlier objective](HICKORY-FIT.md) · [Decision rule](GOALS-UPDATE.md)

The large-model captures are under way. This plan specifies the **exploratory** comparison before fitting new models. The same manuscript groups were used in earlier work. No existing evaluation reference, author annotation or grade enters the estimates or development choice.

## Isolate five kinds of observation

- **Context** uses the earlier 445 features, including the actual choices available at neighboring widths. Its three design-weighted fitted models have already been computed. Use them unchanged.
- **Preference** adds direct outputs of the frozen language model. Convert the three sets of logits over sentence labels to probabilities at temperatures 0.5, 1 and 2. For every offer encode the visible fraction of each labeled sentence, probability on visible and fully preserved content, preference for the best retained sentence, and agreement between the three label tasks. Include simple counts, standardized versions within a level and global statistics of uncertainty.
- **Attention** adds the four depth groups' mean, second moment and maximum attention masses per task. Provide raw values and within-level comparisons. 
- **Tangent** adds the signed derivative, absolute derivative by head, absolute value before cancellation over words, squared derivative and peak. 
- **Finite** adds the signed and unsigned responses under half and 95% suppression with fixed original downstream adjoints. As described in the first plan, these approximate finite responses, even though each normalization is solved exactly.

Fit a negative control with the same size as Finite. Permute the derivative blocks together among the offers within an article and width using a deterministic pseudorandom order independent of the references. Keep attention and direct features aligned. An invalid permutation across widths would confound this check with length. Report the permutation as a control, never as the main procedure.

## Fitting and selection

Use exactly the previous 1,263 fitting papers, 106,131 proposals and ordered-overlap targets. Use HICKORY's 16-step design on the fixed paths for all new fits, the same deterministic LightGBM settings, 384 boosting rounds, and the same three losses. Independent differences compare alternatives separately at each width. Regression predicts their absolute overlap. The joint fit models value changes of whole paths. Use a single numerical thread. Check for any discrepancies on replay. The older Context models remain fully available.

On each of the 384 selector papers, search over all six feature groups, three losses, 96, 192 and 384 rounds, no further score or the earlier direct or projected predictor at 25%, 50% or 75% weight, and the same five width preferences as the older study. Select nested and unconstrained versions separately. A free version always takes the best scoring offer at each width independently and therefore does not need to vary width preferences. Keep earlier decisions available. Check the exact paths, including empty offers, and the same order of the manuscript and addresses.

Choose **one nested policy** using either Tangent or Finite by maximizing the worst difference per width from the strongest observed Context, Preference or Attention alternative at that width on the selectors, including simple independent choices. Break ties by average gain then program order. Use this same criterion for each feature family's best nested and free choices and each individual loss. Carry the matched non-derivative and simpler/stronger controls at the chosen setting, including the matched free version, to every evaluation. Include the best selector mean estimates as additional alternatives. Always disclose which policies change the available information or the ability to replace source words. Never select on a final grade.

## Evidence required

Freeze numerical addresses before grading. Audit all exact quotation runs and signed markers covered by the original scope code. Report the average and each width's ordered word overlap separately. A different target is supplied at each size, which differs from the fixed-question book experiment. Report length, fragmentation and disappearance of source words. The outputs are extractive displays and overlap scores. Neither these scores nor smooth derivatives establish semantic equivalence or factuality.

Use the 1,044 main papers as the primary evaluation. Report the 176 transfer papers and 919 remaining papers separately. Retain the full denominators. Compare the chosen derivative policy to the strongest evaluated direct control at each width with the best competitor recomputed in each of 10,000 paired article resamples. Include earlier HICKORY alternatives, selected ordinary predictors, same-information ablations, the free choices and a comparison constrained to nested plans. For attribution show differences from Attention at exactly the selected configuration and between Finite and Tangent. Give percentile 95% intervals and a simultaneous check across the three widths and the mean. Show delivered regret against the best choices with the references separately. Do not mix the levels' references or promote a secondary comparison when the main one fails.

Report the cost of generating these new observations and the separate cost of selecting the displays. The measurement reuses a stored menu. It does not time the collection service.
