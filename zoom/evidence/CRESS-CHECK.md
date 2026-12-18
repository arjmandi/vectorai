# Can reading one passage teach us about the unread ones?

[Plan](../CRESS.md) · [Source measurements](../CRESS-SOURCE.md) · [Forecasts](../CRESS-FIT.md) · [Mathematics](../THEORY.md#951-what-an-observation-can-teach-us-about-another-excerpt) · [Check design](../CRESS-CHECK.md) · [Paired uncertainty](../results/cress_error.csv)

**One observation helped predict other scores on the same book question. Most of the gain was a common shift.** After eight random purchases the proposed model reduced root mean squared error for unseen answer scores from 5.89 to 3.82 points. After removing the mean shift within each question and allowance the reduction was only 3.39 to 3.25. For the latter comparison the simpler similarity alternatives nearly tied it. These measurements describe the reader's own forecast after seeing a reply. They do not measure correctness against a human reference.

## What was measured?

For each of 480 development questions on 16 books there are many candidate displays at 48, 112 and 224 words. A prediction before reading uses 14 forecasts of where evidence might be, the exact positions of each display, the question, source words and the policies proposing it. The [input checks](../results/cress_val_source.csv) and [corresponding 60-book checks](../results/cress_test_source.csv) reconstitute 478,800 earlier display rewards. The after-reading score adds 27 measurements of just the reply to its own input. Blanking these additional fields left all audited pre-reading scores unchanged. Both predictors used training data from **other books** for their predictions on the development books.

Take the difference between the two estimates at every node. The same random physical purchases were given to each method, exposing all copies bought that way. There were 30,623 starting nodes and 26,740 still unpaid after eight purchases per question. Every question still had at least one hidden alternative. Four of the 1,440 individual widths had none remaining, hence no hidden-node error there. We scored every other hidden node. Each question's original acquisition history stays the same when resampling its book.

The model assumes related score changes at displays with overlapping word positions, vocabulary or coverage of proposed source intervals. It takes the fourth powers of those similarities, averages them, merges repeated physical inputs and adds 15% independent variance. The independent alternative keeps its original forecast at every still-hidden view. Simpler alternatives use just one type of similarity or their unpowered average. The best simpler result is reselected for each comparison. The flow and a single direct linear solve compute the same update.

| Score predicted after eight purchases | Proposed error | Independent | Gain over independence [95%] | Best simpler error | Gain over simpler [95%] |
|---|---:|---:|---:|---:|---:|
| Answer | 3.816 | 5.886 | +2.070 [1.823, 2.318] | 3.703 | −0.113 [−0.190, −0.040] |
| Answer, mean shift removed | 3.245 | 3.392 | +0.147 [0.101, 0.189] | 3.252 | +0.007 [−0.014, +0.032] |
| Support | 1.785 | 3.106 | +1.320 [1.174, 1.475] | 1.780 | −0.005 [−0.029, +0.016] |
| Support, mean shift removed | 1.513 | 1.680 | +0.167 [0.140, 0.197] | 1.525 | +0.012 [+0.0003, +0.024] |

Errors are root mean squared, in points, with lower better. The two centered gains over independence after **one** observation were 0.030 [0.008, 0.051] and 0.026 [0.019, 0.032]. All limits are exploratory after inspecting development errors. The intervals use 10,000 paired whole-book draws. The 12-comparison Bonferroni check across the two targets, two root mean squared errors and three nonzero depths removes the small positive result over the simpler controls on centered support. Equal-question weighting and absolute errors appear in the [complete table](../results/cress_error.csv).

## How accurate is the decision calculation?

A single purchase under the model changes each path's utility by a line in one normal variable. The greatest of the lines is the upper envelope. An [exact identity](../THEORY.md#952-exact-one-step-value-from-the-corners-of-the-best-path) converts its corners into the expected gain from observing that prompt. We can find the corners by asking for the best path at adaptively selected positions. The check also sorts all paths for each candidate.

The [independent numerical check](../results/cress_oracle.csv) compared 2,971 prompt values with explicit path enumeration, sorting and integration on 32 questions. It also checked 1,001 sequential purchases against simultaneous conditioning on 16 questions. Maximum absolute differences were below $6\times10^{-16}$ in means, $2\times10^{-17}$ in covariance entries and $2\times10^{-16}$ in values. All compared acquisitions agreed. Timings in that file cover **different numbers of steps**, so dividing them is not a speed comparison.

Copies of the same input sometimes have different predicted changes because their allowed widths and features differ. At the 342 excess positions above the number of unique prompts, the maximum discrepancy from a prompt's mean across all members was 1.90 points for answers and 2.48 for support. When purchased, a view receives its own estimate. The scalar planning assumption is still approximate.

## What remains to establish?

An improvement in predicting the common score of all alternatives need not change a single ranking. The [acquisition rules](../CRESS-ORDER.md) therefore ask how much a measurement could change the best **whole three-width path**. The decisions must still be tested against real answers, literal citations, direct and independent choices, and the total observed bill. Their estimates cannot certify that generating more replies or using an ODE improves service quality.
