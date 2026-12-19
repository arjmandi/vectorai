# Predicting a description from several hundred excerpts

[Question](VOICE.md) · [Data partition](STORY.md) · [Earlier fitting targets](DISTINCTION.md)

## Inputs

Use a unit vector per source unit, one vector per training description and the 196 inputs to the earlier word forecast. Use all training units. Add a log cost, the three perspectives of the expected ordered match and the three adjusted for its denominator, the previous specialist, and geometric measurements. Each unit should know how well it agrees with its own chapter, with the other chapters, with the two neighbors just inside its chapter, and with the book as a whole. Estimate that chapter's center both with and without the unit. This prevents a chapter consisting mostly of one unit from looking unusually self-consistent by construction. Standardize inputs on training books. The previous word predictors are fitted on this same collection. This is a training advantage that can disappear on a new book.

## Fitting

Compute one weighted mean of unit vectors per chapter with positive attention normalized inside the chapter. Keep a plain word-weighted average as a control. Give the learned version the same word prior and bounded log adjustments from a shared feed-forward network. Normalize the resulting chapter vectors. From each human description we must recover the right vector within this particular book. Use all distinct descriptions with equal weight per chapter and chapters equally weighted within a book. Minimize the cross entropy for this task plus a cosine distance for predicting the correct description and a small divergence penalty for concentrating attention too far from the word prior. Update on whole books. Use one fixed seed and a fixed training duration. Report the first and last epoch and the training cost. No score of an evaluation book enters training.

## Tests

With this same encoder we can measure prediction quality directly by comparing three guesses of a chapter's direction. Use uniform attention over units, average by word count or learn the attention. Record paired differences per book in the retrieval measures and cosine, and check whether progressively integrating the learned attention helps. These tests are secondary and must wait until the corresponding chapter views have been written. The primary judge stays separate. It sees just the words chosen by each method.

For writing, compare candidate excerpts to the predicted directions. Compute the effect of an addition on the log likelihood of the correct assignments, including any attraction of the wrong reader. Use controls with the same estimates and no interaction. Continue to reward an ordered match. The choice of weighting, the role of common book directions and the fixed list of validation candidates will be specified before evaluating these predictions.
