# What the ten settings optimize

This exploratory comparison is specified after training the first library members and before grading development or held collections. [Application requirements](profiles.json) · [Split and controls](STUDY.md) · [Differential equation](EQUATIONS.md)

## Architecture, rate and commitment

For each of 16 designs per family, offer either the whole cap or a 32-byte header plus three quarters of its payload rounded down. Use both rates even when a profile assigns zero weight to storage. The writer inspects the incoming embeddings once. It outputs the family, architecture and rate, then applies **only** that architecture's learned writer. Changing the purpose can change the chosen equation, rate or both. The selected writer produces the same signs for two purposes if the input, design and rate stay the same. A purpose tag alone changes no decoded data.

Use the 15 measurements below to estimate one loss vector per candidate. Estimate each by multi-output ridge regression on 135 development inputs with centered and standardized features. Regress the candidate difference from the within-input candidate mean for each measurement, with a penalty of 10 on the sum-of-squares scale and an unpenalized intercept. The four deployable choices use the intercept or the entire estimate, each scored by the average of all ten preference vectors or the caller's own vector. Break ties in favor of fewer bytes then smaller flag. Predictions need not be probabilities. Store the chosen indices and fit hashes before computing candidate outcomes on the 135 held collections. Hold selection fixed during held-collection resampling. This is inference conditional on the fitted writers.

The input features cover length, allowed payload per position, covariance spectrum, relative variance and block averages, correlations and repetition at several lags, and the public linear reader's attribute histogram, confidence and transitions. These are quantities obtainable from the embeddings without labels. No held outcomes, scene offsets, goals inferred from task names, question text or signed support locations can enter.

## Bounded selection losses

Compute the targets from the input states and two shared training-only readouts. One gives a typed fact with five possible fields. The other predicts up to seven successive words independently from a shared hidden layer, with padding. See [training](TRAIN.md). No ground-truth label enters these costs. Lower is better on every component. Comparisons requiring pairs use only the defined pairs and score zero loss on an empty set. Record any such missing opportunities.

| Term | Measurement on a collection |
|---|---|
| state | Sum of squared errors divided by the sum of input energy and squared errors |
| facts | Fraction of positions whose complete typed fact differs |
| polarity | Mean error rate across present classes of denial and other statements, including false denials |
| wording | Mismatched word slots divided by the union of occupied slots, including insertions and omissions |
| scales | Mean of the state loss on consecutive groups of 4, 16 and 64 statements, including the final partial group |
| links | Fraction of pairs with either fact wrong. For each person or item use the nearest earlier occurrence at least 16 positions back |
| changes | Fraction of consecutive occurrences of the same person or item that differ in content and fail to preserve both facts |
| recent | Fraction of last occurrences per person or item whose fact differs |
| aggregate | Mean total variation over the five attribute histograms including absent fields |
| early | Fact error after half the depth with the complete record |
| unsafe | Early error on the most confident half rounded up, sorting by the minimum margin on active fields with stable ties |
| prefix | Fact error of the completed read using only the actual first packet |
| revision | Fraction of facts that differ between first packet and complete record |
| work | Matrix multiply-add count for the completed state reconstruction relative to the global 32-stage reader for that length |
| rate | Actual record bytes divided by the allowed cap |

One recurrent evaluation uses six square projections and two attention products. Count the initial drive separately. The direct reader uses two evaluations, the continuous reader uses 32. Elementwise, sorting, memory and readout costs are excluded from this **proxy**. Separately time writing and reading. A tree quantizer uses table lookups with no dense products. Give the same fixed and selection controls to a progressive static tree quantizer with a public training-only codebook. Compare wording and answers to original labels in a separate grading pass.

## Boundaries of the test

These links can cross unrelated stories. The update measure uses successive statements, with no supplied version pair. No inference about genuine cross-book reasoning, semantic edits, lifelong memory or multi-source synthesis follows from these numbers. Unreliable output that never changes can score well on revision. Rare assertions can disappear under a small histogram loss. A low preference score is evidence about selection, never an application pass. Traceable quotations require an exact wording match, and denial error must be shown separately.

Use the ten existing profile weights without tuning to outcomes. Show the difference in mean loss between the joint selector and the best fixed choice for that purpose after the fact. Also show the comparison with the strongest fixed or selected static choice. In every 10,000-draw stratified paired resample, reselect the best fixed contender on that draw, and the best static contender for the static comparison. Give two-sided 95% intervals and Bonferroni intervals across **20** contrasts (two primary contrasts for each of ten purposes). Report original scales and signs. Other comparisons are descriptive. A risk comparison to a selected competitor is a bootstrap sensitivity analysis. In particular selection near ties can be nonregular. Check any claimed advantage using simultaneous paired comparisons to every eligible fixed rival.
