# Can we call a specialist for just part of a statement?

**Yes.** Where to ask the specialist matters. The [saved-score comparison](../results/marker_scores.csv) on the 109 less overlapping ContractNLI documents gave **76.62 evidence F1** for selected windows at one eighth of the allowance, versus 72.81 with no specialist, 73.21 for random windows and 74.01 for the earlier whole-statement purchase at this allowance. The best development-selected simpler price got **76.57**. The case for selective specialist use is stronger than the case for recalculating the price.

[Question](../MARKERS.md) · [Calibration](../MARKERS-FIT.md) · [Service plan](../MARKERS-LIVE.md) · [Fractional objective and proof](../THEORY.md#266-the-price-at-which-seeing-another-models-evidence-matters) · [Replication](../REPRODUCE.md#bo-buy-just-the-specialist-windows-that-matter)

## What is the field?

For each of 17 known statements, the first reader estimates how likely each marked region of the document is to contain evidence. It estimates the possible responses of a public specialist. Put a price on selecting a positive link. The value of reviewing a location is how much that extra observation can increase the expected gain above the price, before seeing the observation. At half the optimal model F1 the net surplus is zero. Solving this scalar equation can use multiple rounds of selection. The objective is a ratio of expected counts. The actual F1 of a random collection can differ from its modeled ratio.

The specialist uses overlapping 512-position windows. **31,791 of 171,037** marker and statement combinations on the full test need two consecutive windows. A partial lookup may not use their average until both have been purchased. A program with one bit of memory for the previous window gives the optimal combination at a fixed price. The price update needed at most seven rounds on each group. All [numerical gaps](../results/marker_certificate_test.csv) were below 0.0000000001. [Overwriting every unbought score](../results/marker_poison.csv) changed zero decisions.

The calibration step used 61 development documents. The selected reader preserves the earlier first-stage probabilities, models ten bins of the specialist response for planning, and makes its final decision from a continuous correction and one development-fitted cutoff. The global cutoff is separate from the per-group price. Using the optimizer's own bin and price for acceptance yielded 76.46. No change to a threshold, model or purchase was selected using the 123 test documents in this follow-up. We had seen outcomes of earlier experiments on those documents.

## Separating the effects

At one eighth the system paid for [1,611 of 13,004 windows](../results/marker_bills.csv), because the budget is rounded down in each of 31 groups. It obtained 19,784 complete marker scores. At a common decision cutoff on the 109 documents it [corrected 242 link decisions and damaged 115](../results/marker_changes.csv). A buyer with foreknowledge of which outcomes help could attain [79.09](../results/marker_oracle.csv) with 269 windows at that same cutoff. This is limited to the particular update, scores and caps. The low count cannot be assumed achievable by a real buyer.

| [Primary comparisons](../results/marker_diff.csv) | F1 | Gain of adaptive price | Simultaneous interval for gain |
|---|---:|---:|---:|
| Same first reader, no specialist | 72.81 | +3.81 | +2.70 to +5.02 |
| Random purchase, 128 schedules | 73.21 | +3.41 | +2.40 to +4.52 |
| Same model, constant price | 76.57 | +0.05 | 0.00 to +0.15 |
| Released Laya Evidence v2 scores | 74.59 | +2.04 | −0.34 to +4.31 |

The intervals use 5,000 resampled groups, adjusting four two-sided comparisons. **The prespecified requirement to lead all four fails.** At the same acceptance threshold as the main model, the statement-level forecast gets 74.91 and a fractional assignment of window benefits gets 76.59. The change to a smaller unit of purchase is important. The change to a more sophisticated solver is less important on this task.

The local update using every window reaches 76.45 at its own cutoff. The [earlier complete-document model](CLEAN.md) used more information from the public specialist and reached 77.11. The joint human objective of correct polarity and full supporting quotations is a different test, reported in [the earlier study](OPINION.md). Evidence F1 counts individual marker and statement links.

## Live service, CPU, all statements

We ran every policy from document text and the provided span boundaries. Time includes tokenization, first reader, actual calls to the specialist, price computation, selection, all three expanding views and JSON serialization. Each of the 123 documents has the same 17 questions. Quality is reported on the less overlapping 109. Timing covers all 2,091 decisions. Both public comparisons use the Laya weights and official statement order in this new run, hence a small difference from released scores using a different order. [All scores, including the 123](../results/marker_live_scores.csv) · [Service invoices](../results/marker_live_time.csv) · [Group records](../results/marker_live_groups.csv).

| Service | Windows bought | Warm s | With setup s | Evidence F1 | Complete evidence at three caps |
|---|---:|---:|---:|---:|---:|
| Initial single pass | 0 | 38.75 | 41.32 | 72.81 | 67.97% |
| One thirty-second | 393 | 87.62 | 92.53 | 74.70 | 68.26% |
| One sixteenth | 800 | 133.85 | 138.76 | 75.85 | 68.23% |
| **One eighth** | **1,611** | **229.32** | **234.23** | **76.62** | **68.32%** |
| Same model, constant price | 1,611 | 226.49 | 231.40 | 76.57 | 68.26% |
| Whole statements | 1,596 | 234.48 | 239.40 | 74.01 | 68.29% |
| All windows | 13,004 | 1,615.56 | 1,620.47 | 76.45 | 68.80% |
| Laya, up to 4 per pass | separate reader | 2,365.74 | 2,367.39 | 74.63 | 66.73% |
| Laya, up to 17 | separate reader | 715.60 | 717.25 | 73.32 | 66.25% |

The eighth was [7.04× as fast as full](../results/marker_live_ratios.csv) [6.64, 7.45] and 10.32× [9.75, 10.88] as fast as the four-statement version of Laya. Its advantage fell to 3.12× [2.96, 3.29] against the seventeen-statement version and **0.99×** [0.94, 1.04] against the constant price. The individual live F1 differences versus full and four-statement Laya were +0.17 points [−0.10, +0.50] and +1.99 [0.24, 3.73]. Those [intervals](../results/marker_live_diff.csv) are exploratory and do not replace the four-comparison primary test. Across all 123 the eighth scored 77.51 against 77.26 for full and 75.74 for Laya at four.

For a fixed inventory and a one-point empirical allowance from full, **one sixteenth** is a useful candidate. It saved 12.07× against full review but only 1.69× against the constant price at one eighth. It is also a smaller allowance. A comparison against that same simple rule with only 800 windows would be more informative about the price computation itself. At one thirty-second, mean F1 nearly equaled the public four-statement model for about one twenty-seventh the time, falling 1.75 points behind full. None of these ratios shows that arbitrary new questions can be handled this way.

The [reconciliation](../results/marker_live_parity.csv) found no purchase, available-marker, accepted-link or quotation changes between the corresponding stored and live calculations. Raw probabilities did change. The 188.32 seconds spent inside the specialist dominate 0.20 seconds of allocation in the one-eighth service. Simpler planning alone offers little further saving. Hardware load differed from the [earlier complete CPU test](CLEAN.md). The comparisons above use only the methods interleaved in this run.
