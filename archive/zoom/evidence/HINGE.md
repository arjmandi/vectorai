# Can a better second opinion improve the actual display?

**We can predict when a local probability might move a quotation across a word limit. The resulting buyer failed to beat the simpler ones.** The most important finding was a tight physical ceiling. On the 109 less overlapping documents, the first reader already showed all evidence in 2,138 of the 2,340 views that could possibly contain it. Changing the buyer left the other 801 impossible cases untouched.

[Question](../HINGE.md) · [Frozen choices](../HINGE-FIT.md) · [Proof](../THEORY.md#299-the-price-of-a-signal-for-the-current-display) · [Source](../src/hinge.py) · [Next test](ELASTIC.md)

## A decision worth paying for

For one statement and word cap, compare two displays. One must show a particular segment. The other must leave it out. Neither can exceed the word limit. If this segment's estimated probability of being needed changes, the display decision switches only if the two choices exchange order. An expensive review that always leaves them in the same order has zero modeled value, however uncertain the segment appears. A pair of forward and backward tables prices the switch for every segment. We tested the equation against all possible subviews of small examples.

The first-pass model predicts the conditional distribution of ten possible specialist signals. We score each position's prospective gain at 48, 112 and 224 words and average. Each actual specialist window covers several positions. Where two windows are necessary, the second is complementary to the first. A [purchase plan](../results/hinge_bills.csv) commits windows for the 123 documents in the original groups of up to four. At one sixteenth the policy purchased 800 of 13,004 windows, containing 406,062 unpadded input tokens. It could update 11,466 links in 536 of 2,091 statement decisions. Only fully observed scores were usable. Poisoning all others produced zero measured change under the replay checks.

## Where the equation is exact

Using at most one paid local signal per statement gives an exact optimization for the assumed independent law, with the three widths evaluated individually. It used 767 marker updates. The real reader commits to a broad view before the others and uses a continuous posterior. Those are additional choices. In the main method we allow multiple simultaneous updates and add their anticipated individual gains. The sum can be optimistic or pessimistic even if the fitted model is perfect. For the [best two signals](../results/hinge_pairs.csv) within each of 536 affected statements, exact calculation under the model gave 6.32 expected extra successes across statements, compared to 7.62 by addition. The actual joint value under the model was smaller in 434 cases, larger in 91 and within $10^{-8}$ in the other eleven. These estimates are in successes averaged over caps, before consulting human marks.

## What appeared in the reader

| [Clean evaluation](../results/hinge_grade.csv) | Evidence F1 | Complete views / 3,141 | Mean complete | Gain / loss in views vs first |
|---|---:|---:|---:|---:|
| First pass | 72.81 | 2,138 | 68.07% | 0 / 0 |
| At most one local signal | 72.59 | 2,137 | 68.04% | 10 / 11 |
| All signals in the same windows | 73.71 | 2,144 | 68.26% | 22 / 16 |
| **Complete-coverage purchase** | **73.94** | **2,144** | **68.26%** | **22 / 16** |
| Expected count purchase | 74.02 | 2,141 | 68.16% | 20 / 17 |
| Entropy, selected on development | 75.13 | 2,143 | 68.23% | 18 / 13 |
| Prior F1 buyer at its refitted threshold | 75.45 | 2,145 | 68.29% | 17 / 10 |
| Mixture selected on development | 75.57 | 2,146 | 68.32% | 18 / 10 |
| Fixed positive-decision price | 75.57 | 2,146 | 68.32% | 18 / 10 |
| Full review | 76.45 | 2,162 | 68.83% | 48 / 24 |
| Laya Evidence v2, published 4-claim arrays | 74.59 | 2,130 | 67.81% | 66 / 74 |

Each partial policy uses one sixteenth. These are replay scores. There are 1,047 statement-document pairs with one or more marked sources, each scored at three levels. The F1 column includes decisions on silence. Everyone receives the log-weight renderer in this table. Cutoffs for the local policies come from [the same 61 development documents](../results/hinge_selection.csv) at one sixteenth. That accounts for changes from some earlier [marker scores](MARKERS.md). The published model uses its own cutoff.

The [adjusted paired gains](../results/hinge_effects.csv) for the primary buyer in mean complete evidence were +0.19 points [−0.33, +0.70] versus the first pass, +0.03 [−0.27, +0.32] versus entropy, +0.45 [−0.52, +1.42] versus Laya and −0.03 [−0.42, +0.28] versus the prior F1 buyer. None cleared zero. The primary also lost 1.51 evidence F1 points [−2.18, −0.88] to the prior F1 buyer. On all 123 documents the first pass, primary, selected mixture and full review delivered 2,410, 2,415, 2,418 and 2,434 complete displays out of 3,564. This study reuses earlier test materials.

The **actual constraint** was often the screen. The short, middle and broad views could contain all marked words in at most 422, 889 and 1,029 of 1,047 answers respectively. Merely [allowing independent choices](../results/hinge_nesting.csv) instead of nesting recovered one more complete view with the selected mixture. Forcing costly reviews everywhere recovered sixteen. That is why we tested a different contract in which an answer can use spare words left by another statement in the same document.
