# Freeze comparisons before observing the external model

[Main plan](XPROVENCE.md) · [Word budgets](XPROVENCE-WORDS.md) · [Boundaries](XPROVENCE-BOUNDARIES.md) · [Numerical probes](XPROVENCE-CHECK.md)

We have read the earlier books and negation results. As of this note the external weights have not been evaluated. These remain exploratory comparisons. All test inputs and every corresponding choice must be sealed before reading any development references. Grade development first, seal the two choices per task, then use the test references.

## What counts as a win?

The two primary comparisons are **our registered whole-sentence book selector minus the selected nested adapter**, and **our lexical view minus the selected nested adapter with the same grouped answer reader**. Use literal whole-phrase success for the first and all available questions in a group correct for the second. Use all 1,800 questions on 60 books and all 2,057 groups on 700 source passages. Compare the three widths and the mean of their three rates. Mean differences at fixed denominators are in percentage points. Neither test can by itself clear the full semantic zoom goal.

* Use 10,000 paired draws of whole books or passages with replacement. Keep every observed version, question and width in its sampled cluster, divide totals by the corresponding resampled denominators, and repeat selection **only** for the diagnostic maximum over a stated set of rivals. Use fixed seed 681397 for books and 681398 for negation. Show percentile limits at 95%, plus Bonferroni limits at 98.75% for four outcomes per row. For the two primary rows also show the joint eight-outcome Bonferroni limits at 99.375%. These limits address width multiplicity, not reuse of familiar collections.
* Show the best competing rule by width, and also the **same** competing rule across widths, maximizing its sum of three rates with earlier menu position on ties for that diagnostic. Repeat the maxima inside each draw. Include independent comparators as a separate analysis. At fixed development choices, report both directions of the contrast when useful. Never select one of our settings on test and present the result as a development choice.
* Keep direct whole-sentence and guarded competitors distinct, and the 28 nested alternatives with different proposal access separate from the five-passage comparison. For negation also show the one-reader budgets, individual predictions, complete quartets, question pairs on those quartets, and the 1,107 scope changes. Retain all unsupported references. The gradient and pooling systems from LANTANA consume additional subset readings and provide context only.

## Audits

Report words, original locations, blanks, cue cuts, partial sentences, and how often words or previously correct outcomes disappear. On books, count **literal hits possible only because a sentence crosses out of the five passages** separately. Give each visible character range of a native mask its own match test. No joining over gaps. Count native budget overruns and check complete-sentence closures separately.

On CondaQA use the saved grouped logit vectors. Reconstruct the text of each selected set from original character offsets, with the original gap marker, and compare it with the original renderer. Rebuild the token arrays and compare the signatures of the entire subset ledger with the recorded reader inputs. Check the original lexical inputs and outputs separately. On pairs that require different answers, count identical reader token sequences as a distinct failure mode. If an identical sequence has different stored logits or decisions across rows, report this numerical effect separately. Different inputs by themselves do not establish that the negation survived. Score the actual two answers as well as a forced choice between assigning the two given correct labels in one order or the other. The latter is a diagnostic that uses the answer key.

The recorded costs of external selection and the selected downstream input lengths describe work. This comparison does not offer a complete timing of fresh answers or establish that any solver generated them.
