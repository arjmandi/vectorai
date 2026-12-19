# Decide what to show under a hard length limit

A preliminary development check of the diffuse local word model suggested that preserving the first view costs most at the second, and that planning from the second can help. We saw mean overlap 0.305 for a forward sequence, 0.315 for independent selection, and 0.312 for a joint plan on the first 192 development rows. The earlier sentence method has a stronger short view on the **combined** development data. Use all 384 development papers for subsequent selection. No new evaluation papers enter these decisions.

## Candidate utility

Reward the expected number or chance of matching a visible word plus a possible mention term. A reward for two adjacent words can favor contextual passages. Subtract a fee for each separate excerpt. Divide by the selected word count plus a target offset. Sentences are never joined across a gap. A sentence may be displayed in pieces. Require at least 4 contiguous words, and whenever a sentence is used, retain all caution words in the original rule. Optimize independently at all three budgets first. Use a single ladder with a nondecreasing excerpt limit, nonincreasing minimum length and increasing budget. Try retaining the head or body of the previous policy in addition to independent plans.

## Estimate the cost of the sequence

Start at each resolution in turn, requiring containment in both directions. Fix the middle choice, improve the two ends exactly conditional on that middle, then update the middle subject to those ends. Take the best compatible triple among the resulting states for those settings. This gives a feasible lower bound and the independent optimum gives an upper bound on the predicted reward of any nested path. Measure every gap and the actual reference difference. No theorem says that paying for better predicted reward must improve text. Count every added solve at write time.

## Controls

Use a common setting for initial comparisons, then choose on the same development papers for the signals and reader. Include the old frozen sentence readers trained on whole displays, fixed new local word predictors, the same word models with the new communication link removed and address permutation. Never report the choice of a representation as a test of the causal effect of the differential equation without its matched ablation. Report any gain that relies on a change in text unit, scoring, computation, or allowed output freedom.
