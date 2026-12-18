# Two models answered more negation questions correctly together. Training on whole groups did not explain the gain.

[Motivation and published comparators](../LAVENDER.md) · [Frozen choices](../LAVENDER-FIT.md) · [Sensitivity](../LAVENDER-STABILITY.md) · [Model scores](../results/lavender_summary.csv) · [10,000 paired draws](../results/lavender_paired.csv) · [Edit pairs](../results/lavender_changes.csv)

**Exploratory, supplied passages.** A new combination beat every earlier reader at each width on a demanding test of meaning. A fair comparison gives conventional readers the same observations. They beat this combination. The gain comes with access to several inferences and extra supervision. It cannot establish a saving in reads or time.

## What was the question?

A reader sees an edited passage and a question in isolation. It chooses yes, no or unknown. A group succeeds only if it answers **every available version** correctly. There are 2,057 groups, 1,402 with all four versions present. Count all 7,240 requests, including 89 with unsupported answers. Each of the 700 original test passages and its related edits travels together in the resampling.

The fit uses outputs of two [adapted readers](MYRTLE.md) and a [larger model](DAISY.md). These include the question-only output, where the model cannot see the edit. The fitter can learn to discount an apparent conviction that existed before seeing any passage. Neither the edits' identities nor other versions' answers enter a deployed decision. At each expansion a reader may use earlier evidence but never a future response. All words fit at 224.

A new reward optimizes the chance of getting a whole labeled group right when making independent randomized decisions. See [the calculation in §987](../THEORY.md). The actual decisions use the highest score. Five-fold passage splits on 1,110 development requests selected a grouped rule (350 of 984 group and width combinations) and an individual rule (345). Those requests also helped select earlier checkpoints. They are training data here. This follow-up uses an already studied test panel.

## What changed when we strengthened the benchmark?

Entries are counts of completely correct groups. A gain in brackets is in percentage points with a 95% paired interval. In each draw we recompute the strongest comparison at each width. A control can win at one width even if another wins at the next.

| Words | Grouped | Earlier 462 best | Gain over earlier | New ordinary best | Gain over new ordinary |
|---:|---:|---:|---:|---:|---:|
| 48 | 540 | 492 | +2.33 [0.39, 3.73] | 556 | −0.78 [−2.23, −0.39] |
| 112 | 596 | 517 | +3.84 [1.71, 5.19] | 603 | −0.34 [−1.95, 0.34] |
| 224 | 584 | 531 | +2.58 [0.68, 4.08] | 599 | −0.73 [−2.34, −0.15] |
| All three right | 377 | 336 | +1.99 [0.29, 3.16] | 461 | −4.08 [−5.19, −3.11] |

Against the previous 462 choices the mean gain was +2.92 [1.27, 3.98] and the minimum over widths was +2.33 [0.24, 3.26]. On complete quartets alone, gains were +2.64, +4.28 and +3.00, each with a positive lower bound. But individual accuracy at 224 rose by only +0.81 [−0.38, 1.79] to 63.18%.

Adding 108 ordinary competitors reduces the mean group difference to −0.62 [−1.89, −0.33] and the minimum to −0.78 [−2.47, −0.73]. Even versus the one ordinary rule chosen on development data, the mean gap is +0.36 [−0.44, 1.12]. That ordinary choice scored 547, 581 and 570 groups, with the last gain over all earlier choices narrowly uncertain at +1.90 [−0.05, 3.44]. Training with randomized group membership also yielded strong competitors. The scientific question of whether true group labels are responsible for the gains gets a negative result here.

## What remained wrong?

At full width the grouped rule changed 373 answers on 1,107 scope changes that required a different verdict. Only 285 had **both** verdicts correct. It also changed 52 of 461 that should have held. It missed 724 of 1,276 required changes on affirmative rewrites and incorrectly changed 188 of 1,823 stable paraphrases.

From 48 to 112 words, 710 individual responses became correct and 551 ceased to be correct. The last expansion repaired 195 and broke 242. The best ordinary rule for all-width success used historical scores and lost 399 correct responses across the two expansions against 793 for the grouped rule. Merely keeping the first nonempty verdict would preserve all 540 initial successful groups under the grouped rule, yet reach only 26.40% on the final screen against 28.39% when reading the new context. Report recovery and loss together. Stability can reward failing to update.

**Numerical check.** Of 900 calibration jobs, 12 hit the iteration limit. Two full-data fits did as well. Continuing those fits to convergence changed three development votes in one unselected column and zero test votes. The [13 selections](../results/lavender_dev_choice.csv) held. See the [continuation log](../results/lavender_stability.csv). Replaying the whole grade reproduced the tables. These are local comparisons. The published full-passage comparisons in the [plan](../LAVENDER.md) remain stronger on absolute consistency, and use different training and evaluation rules.
