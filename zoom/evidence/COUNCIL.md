# Can we tell which early answer to trust?

**The reader reproduced 1,549 of 1,552 final choices while saving 22.7% of the question arithmetic.** This is a stronger result for predicting the last layer than for answering the question. A simple fixed reader trained on human choices at layer 28 gave **1,093 right answers**, 31 more than the full language model. When we actually halved arithmetic, the best adaptive policy gave just 581.

[Plan](../COUNCIL.md) · [Equation](../THEORY.md#780-learning-a-causal-path-of-opinions) · [Upper limits](CREST.md) · [Previous hardware study](HORIZON.md) · [Rebuild](../REPRODUCE.md#iq-select-among-seven-early-forecasts)

## The reader's information

At each of eight potential exits the reader sees seven forecasts. Each supplies four scores. The decision must be one of the proposed letters or a request for more computation. The primary method carries four probabilities forward. At each step a linear model scores each letter's current support and the change in that support. A letter's probability grows when its score is above average, in proportion to the probability it already has. The exact solution adds scores over time and applies a softmax. This is equivalent to an appropriate direct calculation.

We fitted two versions, one to predict the model's eventual choice and one to predict the human answer. The new fits used 670 questions on 39 training stories. Another 336 on 20 training stories fixed the starting depth and confidence threshold. Those 59 stories had served as calibration observations in the [original experiment](VELOCITY.md). Its formal risk guarantee no longer applies. This comparison uses the same previously examined 86 development stories. It is an exploratory replay. No new GPU timing enters it.

## Three goals for the same forecast

The first rule tries to match the final choice. The second tries to preserve human accuracy overall and on the 873 difficult questions. The third tries to give the most right answers at half the arithmetic. Each threshold was selected on validation. The first uses the model's choice as its training target. The last two use human labels.

| Rule | Mean layers | Work ratio | Same as full | Right | Difficult right |
|---|---:|---:|---:|---:|---:|
| Full reader | 36.00 | 1.000× | 1,552 | 1,062 | 542 |
| Predict final letter | 27.94 | **1.293×** | **1,549** | 1,061 | 542 |
| Protect human accuracy | 24.73 | 1.459× | 1,275 | 1,021 | 511 |
| Half the work | 17.44 | **2.075×** | 582 | 538 | 292 |
| Current votes alone, fixed layer 28 | 28.00 | 1.287× | 1,356 | **1,093** | **561** |

Work ratios divide original multiply-adds by charged candidate multiply-adds after the story is ready. We count all layers through the chosen stop, the original output projection on fallback and the readout projections needed to know when to stop. Latency, synchronization, scalar features, fitting and preparing the story are separate. A 2.075× arithmetic ratio should not be read as a speed measurement.

**Predicting the final letter.** The selected method exited at layer 24 on 397 questions and at 28 on 888. All 888 agreed with the original. It took more layers on 267, of which 139 went all the way. It disagreed three times in total. One correction and two losses left human accuracy just 0.06 points below the original. The speed ratio in arithmetic was 1.293 [1.285, 1.302]. Our earlier primary policy under a separate guarantee reached 1.113 on these questions. The change in protection matters.

**Protecting human accuracy.** With the fit aimed directly at truth, the policy lost 2.64 points overall [−4.60, −0.77] and 3.55 on difficult questions [−6.18, −0.94]. Both estimated losses exceeded the one-point limit. A different rule with the same fit reached the half-work goal and lost 33.76 points overall. Of the 42 adaptive rules, 12 spent at most half the arithmetic. None of those met either quality test. The best of those 12 reached 581 right answers. The score-history policy gave 599 but did not meet the budget.

[All settings](../results/council_test_summary.csv) · [Every early decision by stage](../results/council_test_stages.csv) · [Price intervals](../results/council_test_ratios.csv)

## Would a simpler rule do as well?

We gave the comparator 114 fixed settings. This includes all original choices and every new fixed vote. Allow a randomized mixture at or below the candidate's actual arithmetic and choose the best in hindsight for each metric. The reported intervals recompute this competition in 5,000 paired story resamples.

| Goal and score | Adaptive | Best fixed mixture | Gain in points and 95% interval |
|---|---:|---:|---:|
| Predict the final letter, agreement | 99.81% | 97.05% | **+2.76 [1.87, 3.43]** |
| Same rule, human accuracy | 68.36% | 70.17% | **−1.81 [−3.37, −0.50]** |
| Protect human accuracy, human score | 65.79% | 64.68% | +1.10 [−0.23, 2.46] |
| Half work, human score | 34.66% | 42.67% | **−8.00 [−10.78, −5.79]** |

The best pair for human accuracy at the first rule's budget used the current-vote model at 24 and 28. The individual 28-layer model corrected 90 original mistakes and introduced 59. It was identified here, after the development results were known. An independent comparison would be needed before replacing the reference reader.

We also allowed validation to choose the voter. The final-letter choice used the accumulated scores without changes. It saved the most work of any tested adaptive method meeting both quality tolerances here, at 1.319×, with 1,541 original choices and 1,061 correct. Its human-oriented choice used just the current votes, scoring 1,034 at 1.474×. Its half-work choice used one change predictor, scoring 574 at 2.178×. These last two failed the human criterion. The two human fits with accumulated scores reached the planned 500-iteration cap. The maximum absolute gradient component was below 0.00000286. All fits used the scheduled final weights.

[Best mixtures](../results/council_test_fixed.csv) · [Paired changes](../results/council_test_effects.csv) · [Validation choices](../results/council_val.csv) · [Fit diagnostics](../results/council_fit.csv)

## Could better stopping still recover the twofold goal?

No, for the current model-matching voter and 15 or fewer disagreements on these questions. At layer 12, 808 questions already had a match among their seven choices. The trained voter picked a match on just 544. By 24 the counts of at least one match were 1,418 versus 1,324. Even if we gave the stopping rule the final answers for free, that voter's upper limit at 15 differences would be **1.863×** versus **2.113×** for the selector that can both choose and stop with hindsight. The most favorable upper bound among the fourteen actual voters was 1.873×. They need a better source of early information or less work per layer. With human labels as the sole target, the ideal chooser can do much better. Identifying its correct guesses in advance is still open.

[Oracle decomposition](../results/council_test_potential.csv) · [Story totals](../results/council_test_books.csv) · [Derivation](../THEORY.md#781-an-upper-bound-for-any-fixed-early-voting-mechanism) · [Price and selection code](../src/council_routes.py)
