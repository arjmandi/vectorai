# Can we learn to bring the last piece of evidence forward?

The [review certificates](ADMISSIONS.md) expose a design limit. With the fixed bounded response law we would need to buy at least 65% of full verification to guarantee the four views on the 20 test books. Reducing the range of possible corrections cost useful evidence. Try changing the first reader, the candidates it sees and the training criterion. Earlier work found small gains from adding the released 32M model to the 400M model. The same books have been used to find these problems. This new experiment is exploratory.

## 1. The scientific question

Suppose each paragraph has an independent exponential reading clock with rate given by a learned score exponentiated. For a required set P let C be the total number of words in all paragraphs arriving through the last required one, in a prefix with no skipping. A reader with exponentially distributed patience of mean b words can see the full answer with probability E exp(-C/b). Train a ranker to put all evidence in view before this patience runs out. Use a distribution of word budgets instead of picking an arbitrary fixed cut at training time. Include partial evidence in the goal. Compare with a standard individual relevance loss using identical initialization, data and training resources.

Derive an exact, stable dynamic program for this probability in small training groups. Test the value and derivative against independent exhaustive order sums. Check gradients by finite differences. Test the effect of replacing smooth probabilities by one fixed order at inference. The prefix objective is a surrogate. The deployment reader visits sites in descending score, skips paragraphs that do not fit and locks earlier selections. Its complete evidence rate must be measured independently.

## 2. First reader

Use the fitted 512-address fragment model to nominate a new shortlist without access to any reviewer. Keep all of the original 32 and add 64 highest-scoring further proposals, then sort this union by the same fragment model with ties broken by the original address order. Training nominees use the existing four-fold predictions that exclude each target book. Score the actual question and the paragraph at each address with the Ettin 32M model. Test the released and adapted models with the same 384-token limit. The earlier Ettin 400M responses remain available only on the original 32. No test annotation is used to prepare a shortlist or score a passage.

Use all uniquely aligned training questions with one to four distinct required positions. Draw seven distinct negatives from the 512 ledger, mixing high-scoring and deeper challenges. Force any missing positives into the training group only. Fit on 16 books. Compare the new loss, direct supervised ranking, the unadapted model and a cheap fragment score. Check all 8 development titles, freeze the selected models, then grade the 20 test books. Select based on complete plus half fractional evidence recovery. Retain the same 19-title primary and one through four-source, corrected and all-request sensitivities. The word limits are 256, 512, 1,024 and 1,536, with a single 1,024-word display and a four-level locked display as separate outcomes. Track word utilization as well as support.

## 3. Cost and computation

A fixed number of 32M calls is a direct low-cost competitor. Compare adaptive first-pass purchases with the strongest fixed and mixed schedules, the previous no-review reader, the original fully judged teacher and the quarter-budget policy. Count the actual token inputs to each model separately. Never price a 32M call as free or credit a simulated decision with a measured speedup. Test how often a single cheap reader can handle an entire request. Where a model changes the display law, the guarantees apply to that new law alone.

Include parity checks at the original 32 against the archived half-precision reader. Keep cold indexing, question features, decisions, neural review, training, work reusing a fixed question and changes of display resolution separate. No claim of world-leading quality follows from a different target, input budget or task.
