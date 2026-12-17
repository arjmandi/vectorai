# Selection rule for the chapter experiment

[Research question](DISTINCTION.md) · [Earlier experiment](evidence/EMPHASIS.md)

## Two estimates

The training signal for a unit is the change in longest common subsequence when the unit joins the current account, divided by its whitespace word count plus four. The empty control evaluates the unit alone. The conditional model averages changes at each of the three scales. The F1-adjusted alternative subtracts the old matched fraction times the lexical length of the new unit before dividing. This is the exact F1 change scaled by half of the new denominator. There is also a fourth, older model that forecasts the original specialist score. A positive entry in the unit-by-term matrix counts occurrences of a stem, including repetitions inside a unit.

Form one estimate of what each chapter's description would contain. Use the existing table of estimated occurrence probabilities for the chapters, including imputed probabilities where the source lacks a word. Add a factor of $1 + 0.25\log(1+c)$ for $c$ local occurrences. Reduce the influence of function words to 10% and give other terms unit weight. Give both the expected descriptions and the displays a factor of $(1+\mathrm{idf})^{1/4}$, then normalize each description to length one. A display has the weighted word counts of all its exposed source units. Normalize this vector by the square root of its squared norm plus 16, so that the initial zero display is defined.

Compute all description-to-display dot products and use a softmax across each row after scaling by 16. A new unit changes one column. Compute the exact change in the sum of the log probabilities of the correct chapters. Measure this change per $(4+c)^{3/4}$, using the candidate's whitespace length for $c$. Contrast five mechanisms.

* Use the finite change with all current competitors.
* Keep just the first derivative in logit space.
* Reduce the reward to the change in the diagonal score minus the mean change in its column. This has no feedback from other screens.
* Use the diagonal change alone.
* Use the diagonal-minus-mean change at empty displays throughout.

Within a chapter standardize the forecast by the standard deviation of that forecast across its units, with a small numerical floor. Standardize the competition signal over all units not yet selected in that chapter, including long ones. Combine the two standardized values. Select the chapter with least text already visible, then add its highest scoring unit that fits, using source order for ties. Skip chapters when nothing else fits. At the next level keep the earlier units and recompute all gains. Verify that accumulated log probability changes agree with the direct log score at every scale. The displayed words always return to source order.

## Choosing the primary writer

On the validation books try both conditional forecasts with competition weights 0.25, 0.5, 1 and 2. Try the empty and original forecasts at weights 0.5 and 1. Also give all four forecasts a direct reading with zero weight, and the conditional count forecast a diagonal-minus-mean comparison at 0.5 and 1. Reopen the earlier specialist, repeat, half and half-sum addresses. No feedback from an external identification model enters the writer. Use validation scoring only to choose the final rule.

Choose from the eight conditional forecast plus exact competition designs by the greatest mean identification among those within 0.3 ROUGE-L points of the specialist. If none qualify, choose the one with the highest ROUGE-L. Break ties by the other score and then earlier menu order. Select a direct comparator separately using the same requirement across the zero-weight and diagonal-minus-mean candidates. Publish the entire validation table. For each chosen design report its three widths on the 15 test books. For the main design include the four competition alternatives, reverse initial chapter tie ordering, and the other forecasts at the same weight. Compare also to using a common matched density from the middle level at all three widths and to restarting at each scale. Report the latter's actual discarded words.

The [previously fixed primary criteria](DISTINCTION.md) concern comparison to the specialist. A distinct question is whether competition itself is effective. Report paired lower and upper limits for the comparisons with direct and first-order controls regardless of the outcome. Differences on this repeatedly studied panel warrant independent replication.
