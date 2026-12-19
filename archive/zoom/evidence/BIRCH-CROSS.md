# Why did the same reader lose eleven matches?

[Diagnostic plan](../BIRCH-CROSS.md) · [Earlier reader](POOL-VIEWS.md) · [Second fit](BIRCH.md) · [All four combinations](../results/birch_cross_summary.csv) · [Paired changes](../results/birch_cross_changes.csv)

**Switching the response records alone changed zero success labels. Switching the fitted scoring rules moved 352 excerpts and lost eleven matches on balance.** Small numerical differences matter here because a separate model learns how to use the neural replies.

## A controlled swap

The same neural weights scored the same question and region pairs twice, once in a larger set shared with other systems and once on this list by itself. Different batch shapes affected 963 of 23,040 fitting margins and one pair of leading endpoints. The three scoring models that consume replies were fitted on those data with the same [training procedure](../src/guten_estimate.py). The three models used before reading were held fixed. To separate effects, evaluate both versions of the scoring rules on both sets of saved replies. No additional inference or fitting.

The [replay](../experiments/birch_cross.py) required exact agreement with both earlier trials for all 33 depths, including every initial ranking score, reply score, token bill, displayed start, objective value, match label and source overlap. The two other combinations underwent the same [physical check](../results/birch_cross_audit.csv) against the text. The table counts complete matches across the three excerpt widths, using the same fixed schedules for every column.

| Schedule | Both earlier | Change replies only | Change fit only | Change both |
|---|---:|---:|---:|---:|
| After each reply, validation (1,440) | 700 | 700 | 691 | 691 |
| After each reply, evaluation (5,400) | 2,717 | 2,717 | 2,706 | 2,706 |
| Two rounds, evaluation | 2,713 | 2,713 | 2,702 | 2,702 |
| Decide up front, evaluation | 2,747 | 2,747 | 2,735 | 2,735 |
| Fixed three, evaluation | 2,683 | 2,683 | 2,679 | 2,679 |
| Fixed 32, evaluation | 2,749 | 2,749 | 2,734 | 2,734 |

Across 36 schedules on each split, the effect of replacing the replies alone was always zero on each binary hit label, conditional on either fit. A few starts and purchases still changed. For example, in the two-round rule with the newer fit, replacing the replies moved two starts and bought one more region for 159 extra tokens. There was no [interaction on the hit metric](../results/birch_cross_interaction.csv). For the four columns A, B, C and D, the interaction is (D − C) − (B − A), the difference between the two conditional effects of the new replies.

## Consequences for comparison

The primary rule decides after each reply. In evaluation the fit alone changed how much was bought for 114 questions, adding 1,274 tokens. Of the 352 excerpt changes, 20 repaired a miss and 31 lost a success. The difference was −0.20 percentage point [−0.59, 0.20]. On validation the same rule changed 102 excerpts, gaining four and losing thirteen. The difference was −0.63 point [−1.25, 0.00]. The earlier rule just met the 700 target. The later fit made it miss by nine.

The fixed three-read control crossed the 2,682 floor in the other direction when going from the later fit back to the earlier one. This matters because a few views can change which competitor determines the price. Preserve both fits in future comparisons. Use an equally trained teacher to estimate the effect of changing a network and retain the strongest previous fixed reader to estimate the cost of serving users.

This was a diagnostic after observing the validation change. Intervals use 10,000 paired whole-book resamples. They describe variation over books conditional on these two fits. They do not measure variation from repeated training, other devices or new data. The comparison isolates the fitted functions responsible for the change. It cannot say which individual training example caused a split to move.
