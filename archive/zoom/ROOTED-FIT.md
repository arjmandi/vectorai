# Conditioning on hypothetical judgments

## Preparation

For each question, sort the 512 proposals by decreasing `faces_relative` logit, increasing paragraph ID for ties. Keep the four ordered `role_faces` responses for every item. The fitting scores are the [four disjoint predictions](experiments/subjects_prior.py) in `SUBJECTS-INPUTS.sha256`. Development and evaluation reuse the files identified by `ROLES-VAL.sha256` and `ROLES-TEST.sha256`. On fitting data with a unique mapping count all required addresses $h$, those among the 512 $k$, and the subset $M$ among the first three. Verify the match to the identified proposal files. The examination of terms in fitting data is separate from all features.

## Learning

Use the visible question, passage sizes and distribution of scores and responses to fit the joint probability of $(h,k)$ among 14 possible pairs with $1\le h\le4$ and $0\le k\le h$. Use 125 multiclass CatBoost iterations of depth 4 with rate .08 and mix with 2% of a uniform distribution over the pairs. For $k>0$, start with a weighted draw of $k$ distinct passages from the 512. Each set has probability proportional to the product of exponentiated scores divided by temperature in log space. Keep just the implied probability of each subset $M$ in the first three, then reweight the other 509 according to the reader. A draw of $t=k-|M|$ distinct remaining items uses the same product rule with the new weights. A draw of zero has one outcome. This procedure leaves the initial distribution of $M$ unchanged.

Fit three matched ensembles of binary trees for the remaining items using the same sample and labels.

1. **Local** includes query, score, position, size, individual and relative role responses, and lexical features of one candidate against the question.
2. **Pairs** adds ordered relations to each of the first three paragraphs, including location, common terms, capitalization and whether the term appears in the question. All relationships are visible at prediction time.
3. **Conditioned** adds the three status bits, pooled matches to the indicated paragraphs, and complementarity with the parts of the question these paragraphs appear to cover. Use actual status for fitting only. Evaluate the tree on **all eight hypothetical assignments** at read time.

Use every visible positive, all of ranks 4 through 35 and a uniform sample of another 32 from ranks 36 to 512 without replacement. Give a retained negative from the latter group weight 477/32. All forced examples get unit weight. Use CatBoost with 175 iterations of depth 6, learning rate .085 and leaf penalty 3. Use a single processor thread per fit. Keep seeds and feature definitions in the source freeze.

## Calibration

Fit the initial temperature $R$ by the negative log likelihood of the observed subset $M$ given $k$. Then for each tree use the log score $(1-\beta)s_i+\beta b_i$, where $s_i$ is the initial logit and $b_i$ the tree output. Fit the temperature $T$ of that blend and $\beta$ on the conditional likelihood of the observed set of remaining addresses given $M,h,k$. Average per work over development cases with unique mappings, including cases with zero visible addresses. Temperatures come from {.65, .85, 1, 1.25, 1.6, 2}. The blend weight comes from {.25, .5, .75, 1, 1.25}. Include the unmodified initial scores separately with a fitted temperature. Ties favor smaller blend weight then smaller temperature. For evaluating conditional likelihood a known $M$ is an argument of the joint density, never a feature of the automatic decision.

## Comparisons

Grade raw scores, local and pair fits, and the following readings of the conditional fit. Use the mixture of all eight states with stepwise gains in **complete support plus half the supported fraction** as the primary blind choice. Also try ordering by expected fraction alone, averaging logits by the posterior, using the single most probable mask, assuming the first one, none or all three are useful, and the separate feedback diagnostic. Retain the three initial passages in every case. Give equal scores to the earlier rank first. The original `original_relative` reader can choose any first three and is an external control.
