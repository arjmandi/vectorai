# Can we choose a better reply using other replies to the same question?

[Design](../POPPY.md) · [Field](../POPPY-FIELD.md) · [Fitting and selection](../POPPY-FIT.md) · [Proof](../THEORY.md#946-which-information-can-be-obtained-from-agreement-among-generated-replies) · [Paired comparisons](../results/poppy_paired.csv) · [Length check](THYME.md)

**Yes against the earlier single choice. The strongest direct choices still win.** The joint selector reached 18.82 mean F1, up 3.73 points [3.25, 4.20] over the earlier 15.09. It also forfeited 60 complete supporting phrases across 5,400 displays, while using roughly 63 reader prompts per question. Matching the information available to the direct selectors reverses the answer result. Their best per-width choices reached 20.54.

## What was the question?

Take the same book, question, decoder and evidence limits. Could we distinguish useful answers *without seeing the reference*, turning some of the opportunity identified by [access to the key](PEONY.md) into a real policy? Here we use only the 220 earlier alternatives also available on development. The earlier ceiling had 222, including two sentence closure diagnostics. Among the 220 there are 112,165 distinct nodes, 546,971 adjacent inclusion links and [1,570,691 legal three-view paths](../results/thyme_books.npz). Views at the same width merge if they contain the same positions. Outputs are the actual responses to those views. Each nested choice retains all earlier source positions. The three budgets apply to the **evidence** alone.

Score how a reply agrees with others, and how the agreement changes if we give more weight to nearby source positions or similar source words. The derivative gives the covariance between similarity and agreement. At finite strength the reweighted mean can be calculated directly. We also let a signal propagate between legal expansions until it reaches equilibrium. Compare it with one update on the same links, ordinary votes, thresholds on similarity, local observations alone, the earlier choices and a permutation of the added features. This keeps the ordering of the information, the observations themselves and the computation of their effects distinguishable.

We fitted two targets on 480 questions from 16 development books, with four whole-book folds. A complete supporting phrase requires its actual source positions, not just similar wording elsewhere. A fixed [choice](../results/poppy_choice.csv) maximized the worst development difference from the direct alternatives across F1 and phrase coverage at all three widths. We also selected separate answer and citation specialists. All evaluation choices were stored before grading. This work is exploratory on 60 familiar books.

## What survived comparison?

| Evidence words | Earlier F1 | Joint F1 | Answer specialist | Strongest direct F1 | Joint support / 1,800 | Strongest direct support |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 15.16 | 18.07 | 19.33 | 19.95 | 693 | 714 |
| 112 | 15.20 | 19.49 | 20.56 | 21.19 | 1,023 | 1,062 |
| 224 | 14.90 | 18.89 | 19.92 | 20.48 | 1,201 | 1,236 |

The strongest direct columns are separate maxima for each width and outcome over 472 direct choices, including 220 earlier, 12 untrained and 240 learned choices. They give a demanding comparison, with no switching per question using the key. We reselect the maxima in 10,000 paired whole-book draws, retaining each book's 30 questions and their three views together. Pointwise 95% limits are given here. The [full table](../results/poppy_paired.csv) also gives simultaneous checks for four and eight comparisons.

* **Joint selection.** The three F1 contrasts against the direct maxima were −1.88 [−2.38, −1.55], −1.70 [−2.15, −1.33] and −1.59 [−2.05, −1.17]. Mean support trailed by 1.76 points [−2.41, −1.35]. Against just the strongest 220 earlier alternatives the mean F1 gain was 3.38 [2.78, 3.69]. The strongest nested direct reader reached 19.96.
* **Does the field matter?** Compared with the matched one-step reader the mean F1 change was +0.26 [0.13, 0.40]. Against the matched shuffled control it was +0.12 [−0.01, +0.25], and against the directly selected joint method −0.11 [−0.33, +0.13]. The direct selector can exploit most of the same observations.
* **Specialization.** Focusing on the answer reached 19.94, +0.35 [0.19, 0.51] over the separate direct development choice, −0.02 [−0.31, +0.08] against the strongest nested direct alternatives and −0.60 [−0.87, −0.42] against the unrestricted direct alternatives. It retained only 667, 985 and 1,176 phrases. Focusing on the evidence recovered 692, 1,042 and 1,223. Neither specialty qualifies on both outcomes.

The joint selector gave 4, 3 and 4 exact replies. F1 fell for 651 questions at least once, including 52 with two declines. On 121 transitions F1 fell as the complete phrase first became visible. No earlier word disappeared, but 198 questions had a change in a detected answer polarity cue. A change can be an improvement or an error. The [human-edited negation test](BLUEBELL.md) illustrates why the distinction matters.

## What did we buy?

The [evaluation inventory](../results/poppy_test_features.csv) has 112,612 distinct prompts within requests, including 1,751 additional empty controls. These correspond to 29,007,556 unpadded input tokens and 1,006,185 generated tokens, before charging localization, scoring and formatting. The [development run](../results/poppy_val_reads.csv), including control prompts, used 32,180 generations and 2,155 seconds of generation under load. Earlier single choices could dispense with nearly all of these calls. The allowance excludes the generated reply, which also grew. A [length-only comparison](THYME.md) tests that simpler explanation. The two acquisition studies ask whether [preserving a fixed vote](VERBENA.md) or [seeking better answers directly](../CRESS.md) could reduce the bill.
