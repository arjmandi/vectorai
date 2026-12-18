# Can an isolated reader expose a change in meaning more often?

**Yes compared with the earlier selector. The strongest direct alternative did slightly better.** At 48 words the new reader exposed every required wording difference in 1,780 of 2,057 groups, up from 1,722. Training for the simpler per-version objective reached 1,784. No answer verdict entered these counts as a model prediction. This exploratory experiment tested what the person reading the excerpt could see.

[Motivation and comparators](../CATNIP.md) · [Fit](../CATNIP-FIT.md) · [Decision rule](../CATNIP-GRADE.md) · [Earlier limits](THISTLE.md) · [Proof and gradients](../THEORY.md#994-learn-which-differences-to-reveal-by-propagating-sets-of-witnessed-edits)

## How we used the edits

Consider an original passage and a rewrite for which the question has a different answer. A witness is a whole displayed sentence on either side absent, word for word, from the entire other passage. A witness need not explain the verdict. For the primary measurement, require at least one such witness for **every** pair with different answers in the same group. The 331 groups with no change requirement stay in the denominator and count automatically. Also check every pair, irrespective of label.

The fitting set includes 1,458 groups with four versions. A model predicts which sentences could witness a difference, from the isolated text, competing sentences within it, and the question. The sentence predictors see only the other four of five passage folds for each training request. For development and evaluation they use the 474 fitting passages. The human cue, annotated sentence, alternative passages and other questions from the same passage are unavailable when choosing a view.

The field tracks probability on the possible combinations of witnessed pairs. At most six pair bits per group suffice. Each version receives the change in group probability produced by choosing one nested path instead of sampling a path from the current rule. At inference each version independently uses the largest score. The earlier formula for exposure makes it possible to remove paths that can be enlarged at both widths without displacing any earlier sentence. The fitting search fell from 8,636,441 paths to 744,102. That operation preserves optimal literal exposure. The distribution over paths changes.

The [12 fitted objectives](../results/catnip_fit.csv) reproduced all coefficients on a second fit. The largest error in a directional derivative of the complete fitting objective was $1.33\times10^{-11}$. Explicit small cases checked the maximal menu, expectation, gradients and best layouts. This validates the computation and leaves its value an empirical question.

## Results by allowance

Each column counts groups with all required witnesses out of **2,057**. The first two fitted choices used the 328 development groups and tied at 624 of 656 short and medium opportunities. The final row selects a different strongest direct policy if appropriate at each width, including independent layouts using the same fitted scores.

| Sentence rule | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Earlier question overlap and cues | 1,722 | 2,022 | 2,057 |
| Selected joint objective | 1,780 | 2,036 | 2,057 |
| Selected per-version objective | 1,783 | 2,035 | 2,057 |
| Best direct among 121 alternatives | 1,784 | 2,042 | 2,057 |
| Label-informed ceiling from the earlier test | 2,006 | 2,057 | 2,057 |

[Development selections](../results/catnip_choice.csv) · [All test paths](../results/catnip_test_summary.csv) · [Paired comparisons](../results/catnip_paired.csv)

With 10,000 paired draws of the 700 original passages, the selected joint path improved exposure over the earlier selector by **+2.82** [1.31, 4.36] and **+0.68** [0.05, 1.31] points on the shorter screens. The two-width adjusted lower limits were +1.07 and −0.05. Against the 121 alternatives, reselecting inside each draw, the differences were −0.19 [−0.73, 0.05] and −0.29 [−0.92, −0.05]. The full screen always contains the entire source. Its zero gain is structural.

If every pair must be distinguishable by a witness, even when both answers agree, the joint path gave 1,667 and 2,022 groups against 1,573 and 1,997 before. The strongest direct rules gave 1,665 and 2,028. On the separate identity test, conflicting labels with identical visible inputs fell from 333 groups to 271 at 48 words, while the best direct choice left 264. At 112 the corresponding counts were 35, 21 and 15. There is no vocabulary exclusion for this identity check.

## Integrity and decision

We reconstructed 3,851,680 screens including the empty starting view, on 7,240 requests under 133 policies. The 100 nested policies lost no earlier words. All sentences and their exact source spans passed independent checks. The selected path displayed 292,822 words at the shortest setting compared with 299,054 before. Fourteen short views stayed empty. Independent choices lost words in 12,379 expansions over the 33 policies. Only a separate test can show whether a changed excerpt actually improves reading. Continue with the ordinary control beside the joint path. Neither one by itself can improve the largest view's exposed text.
