# Can we identify a chapter from an account that also reads like a summary?

[Two previous attempts](evidence/EMPHASIS.md) · [Data and task](STORY.md) · [Chapter identification](CHAPTER_RETRIEVAL.md) · [Earlier signals](PORTRAIT.md)

## A specific obstacle

A specialist estimates an ordered match between a sentence and a future account of the chapter. Two sentences may depend on the very same phrase in that account. A selector can count it twice and produce a generic view. We previously estimated how much two descriptions might have in common. We did not charge a display when it also attracted descriptions of *other* chapters in the same book.

First estimate the **change** in ordered match when an entire source unit is added to a partly visible account. Then let all the views of that book compete for the likely reader. The first calculation concerns word order. The second concerns identity. Neither assumes there is a known paraphrase at writing time.

## Measuring a change

* Use the 128 fitting books with at least two aligned chapters that were used by the earlier term predictor. Train only on those books. Keep the 19 validation and 15 test books from the previous work. This is further development on familiar material.
* For every training chapter, expose a random set of whole units. At each of the three scales use six draws with mean word allowances spread from one half to one and a half times the target, clipping at chapter length. Tilt the probability toward the earlier specialist. The allowance controls the *expected* length of the training mask. Use hard caps for all delivered displays. Add an empty-context control.
* Against each human reference compute the exact difference in longest common subsequence when one unit is shown or hidden at its original location, for all units. Compute both the match count and how the F1 denominator changes. Compare against exhaustive insertion on short examples and the earlier full dynamic program on a selection of training chapters. Record differences in time, memory required by the score tables and the labels themselves.
* Teach source-only models to forecast these changes at the three scales. Give a direct, empty-context alternative the same input features. Keep MiniLM outside all training, indexing and selection of individual passages. The fitting-book specialist and term forecasts are allowed as teacher features. They were fitted on these same training books, so their errors there may be smaller.

## Competing displays

For each chapter estimate the prominence of each term in an unseen account using the frozen term model and observed source occurrences. For the new displays, measure a match between that predicted account and each possible displayed view. Normalize the scores across the book's competing views. The quantity to maximize is the sum of log probabilities assigned to the correct chapters, plus a reward for ordered matches. Improving one view can harm other views. Use a differential equation for the change in these probabilities as a unit appears. Include direct updates, a rule ignoring interference, an unchanging ranking and an otherwise identical approach with the older credit. The exact numerical choices and validation menu will be frozen before scoring the validation books. Use those books to select one procedure. Keep the final choice fixed for all widths on test.

## What counts as a useful result

Keep the previous target. The test should gain at least four percentage points of identification over the original chapter specialist while losing at most half a point on ROUGE-L. Require both one-sided paired lower bounds to reach those thresholds for a positive conclusion. Use 10,000 book resamples and the 2.5th percentile for each lower bound. Also report the direct competitor, all three budgets, the 35% repeat rule, the earlier half-protected policy, a lexical judge, storage, reading cost and individual reversals. Score all accounts for each chapter, then chapters for each book, then equal-weight books. The primary metrics average the three levels equally.

The writer gets only the new source edition and aligned chapter boundaries. Seal source positions before grading. Every retained unit must appear intact, in source order, at the same address at later levels. All methods must fit the 64, 144 and 256 whitespace word limits, including on very short or unusually formatted material. The reader can reopen the full chapter. No claims of textual reconstruction from the score function alone, fact verification, or superiority to state-of-the-art generation follow from improving either proxy.
