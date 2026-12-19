# Can predicting the whole visible answer improve the actual display?

**The additional direct controls changed the conclusion.** Relative to the 856 earlier nested, wider-guard alternatives, our chosen policy found 53 and 34 more complete literal answers at 112 and 224 words. It lost seven at 48. Adding 387 direct alternatives with the same guard and nesting conditions left it behind at all three widths. The user’s semantic zoom test is still open.

[Predeclared comparison](../OREGANO-ZOOM.md) · [Reader decisions](OREGANO-ANSWER.md) · [Exact visibility calculation](../THEORY.md#1005-what-can-one-complete-visible-quotation-certify) · [Measured screens](../results/oregano_eval_zoom_summary.csv) · [Paired comparisons](../results/oregano_eval_zoom_paired.csv)

## Full literal answers on the screen

For each question an unmarked page supplies candidate windows. Two separately trained readers assign probabilities to answers of up to six pieces. Score candidate layouts by recomputing the probability of revealing all pieces in their original positions. Use the same candidate menu for both readers. The primary uses the structured reader and estimates of passage relevance from two additional earlier readers. Where possible, retain the whole candidate quotation at 48 words. Larger screens retain all earlier positions. The independent alternative can start over at each width.

| Policy or strongest competitor per width | 48 | 112 | 224 | Mean lead of primary, points [95% interval] |
|---|---:|---:|---:|---:|
| Primary, complete-answer probability | 2,327 | 2,582 | 2,805 | Reference |
| Same procedure on the direct reader | 2,306 | 2,561 | 2,789 | +0.25 [0.09, 0.41] |
| Same procedure scoring singles | 2,328 | 2,584 | 2,804 | −0.01 [−0.04, 0.03] |
| Additive endpoint bound | 2,327 | 2,594 | 2,813 | −0.09 [−0.17, −0.01] |
| Earlier 856 matched direct alternatives | 2,334 | 2,529 | 2,771 | +0.34 [0.04, 0.53] |
| All 1,243 matched direct alternatives | 2,344 | 2,606 | 2,815 | −0.22 [−0.40, −0.16] |
| All 2,046 direct alternatives | 2,510 | 2,710 | 2,874 | −1.62 [−1.93, −1.37] |

Credit requires visible words for every part of at least one accepted literal answer, including its original address. Keep all 7,830 evaluation questions in the denominator. The chosen policy's coverage was 29.72%, 32.98% and 35.82%. It trailed the expanded matched set by −0.22 [−0.54, −0.10], −0.31 [−0.57, −0.18] and −0.13 [−0.29, −0.04] percentage points. Against the entire direct set the deficits were −2.34 [−2.79, −1.95], −1.63 [−2.03, −1.32] and −0.88 [−1.17, −0.66]. Each of 10,000 paired normalized-title draws reselects the competitor separately at each width. The linked tables include simultaneous intervals, a single-policy comparison and the weakest width. These are exploratory on familiar pages.

## What accounts for the gap?

* **More than one location.** The otherwise matched one-run option found 1,782, 1,993 and 2,239. Allowing three excerpts increased coverage by 6.96 [6.35, 7.58], 7.52 [6.90, 8.13] and 7.23 [6.63, 7.83] points. The ability to cover several plausible locations matters before the reader knows where the answer is. [A grader](KAPOK-GRID.md) given the correct choices would need more than one excerpt for only three additional short views in the later restricted proposal bank. The banks and information available differ.
* **Cue protection.** Keeping the same procedure with the earlier narrower inventory produced 2,493, 2,688 and 2,860. This costs the wider guard 166, 106 and 55 literal hits. The earlier guard can cut more sentences. Neither inventory certifies semantic correctness. The wider one remains primary.
* **Pinning the answer.** Without a mandatory candidate, the corresponding policy found 2,336, 2,584 and 2,803. This small change alone cannot account for the shortfall.
* **Passage cost.** With only the rank prior, the structured reader found 2,326, 2,591 and 2,798. The strongest 177 matched direct options with the limited observations reached 2,344, 2,606 and 2,800. The mean gap was −0.15 [−0.27, −0.09]. Do not interpret the extra priors as costless.
* **Source overlap.** The primary got 2,309, 2,563 and 2,783 in the 4,177-question earlier group and 18, 19 and 22 in the 3,653 others. In the latter group only 87 have an accepted literal answer. The matched leaders reached 24, 26 and 26 there. The small group of graded literal alternatives limits transfer conclusions.

## A visible answer is different from a delivered answer

On the primary screens the complete supporting passage was present in 226, 874 and 2,040 cases. The answer and the support from the **same voter** appeared together in 201, 711 and 1,601. The strongest new matched alternatives for this joint outcome had 337, 1,331 and 2,257. Choosing the answer's location and showing its full context have different objectives.

The actual fixed proposal was visible in 6,740, 7,071 and 7,414 cases, including incorrect ones. After the frozen confidence cutoff the system issued 2,173, 2,275 and 2,403 visible literal answers, of which 960, 1,006 and 1,066 were correct. Short-answer F1 reached 34.11, 35.11 and 36.39. Mean displayed words were 46.28, 107.84 and 223.26. The primary used 2.86, 2.91 and 2.94 runs on average. Empty screens count as failures. Every primary path passed the nesting, address and cut checks. A successful mechanical check still cannot establish correct interpretation.

## Accounting and reproducibility

Two readers, four constraints and 94 layouts produce 752 alternatives. We checked 2,001,072 individual screens on the [887 selection pages](../results/oregano_val_displays.csv) and 17,664,480 on the [7,830 evaluation pages](../results/oregano_eval_displays.csv). Each export was rebuilt. The latter export spent 805.12 seconds constructing the alternatives and 865.26 seconds overall during shared machine use. Times include evaluating many unserved alternatives from prior neural observations. They omit the earlier retrieval and neural calls and cannot measure service speed. Rereading the source records reproduced each title total. Replaying only the anonymous totals reproduced 6,768 summary rows and 630 paired comparisons.

[Selection check](../results/oregano_val_zoom_paired.csv) · [Title totals](../results/oregano_eval_zoom.npz) · [Layout code](../src/oregano_display.py) · [Grading](../src/oregano_zoom.py) · [Comparisons](../src/oregano_panel.py)
