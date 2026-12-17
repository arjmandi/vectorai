# Can we learn directly when one more read will help?

[Training data](../LARCH.md) · [Frozen choices](../LARCH-VIEWS.md) · [Heat equation](../THEORY.md#855-what-diffuses-between-two-requests) · [Reproduce](../REPRODUCE.md#jt-predict-the-signed-gain-in-the-next-view-using-diffusion) · [All results](../results/larch_summary.csv)

**The most successful setting for the primary model on validation was to ignore the differences between questions.** The model read the first seven regions for every question, one at a time. It achieved 2,746 complete quotations out of 5,400. A single batch of seven reads per question returned exactly the same results. The [earlier score model](CEDAR.md) obtained 2,701 with under a third as much neural input.

## What was the signal?

The count of complete quotations takes values zero to three. Every action can rescue a missing phrase or destroy a useful one. We trained on 24 books, each time fitting the scoring models on 18 and measuring the changes on six others. These are [four folds](../results/larch_folds.csv) of the existing training panel. Fitting the passage heads on all 24 and grading those same books would overstate the success rate.

| Training records across 720 questions | Unpaid | First read | Eight reads | All 32 |
|---|---:|---:|---:|---:|
| Each book excluded from fitting its predictions | 955 | 1,025 | 1,077 | 1,074 |
| Each book included in fitting its predictions | 1,105 | 1,163 | 1,278 | 1,278 |

The count changed on **138, 54, 38, 15, 3, 6, 4 and 0** of the 720 held-out examples at successive steps. Only 258 of 5,760 transitions carried a nonzero change. There were 122 net improvements. Changes in the wording that neither added nor lost the complete phrase receive no credit under this measure. [Training book accounts](../results/larch_training.csv)

## How we used the equation

A point in the field describes the initial ranking and the part already checked with the neural reader. Give each training point a mass and a signed change of reward. Diffuse the mass and the weighted change independently, then divide. This is a local forecast. A second calculation works backward to include the value of later observations. Each question can decide again after seeing the next reply. We can evaluate the heat equation directly at the observed point. This experiment uses a fitted field of histories and has no separate image generator.

The [normalization test](../results/larch_balance.csv) found a genuine numerical problem. If all observations were compulsory, equal initial mass should reproduce the mean change in the training records. For the larger feature set with kernel width 0.5 the forecast was 0.14879 complete phrases per question against 0.16944 observed, a 12% understatement. Giving the training transition matrix unit column sums as well as unit row sums reduced the largest mean error across all balanced trials to less than $10^{-13}$. This corrects the average under forced reading. Learning which particular changes are worth buying is harder.

## What changed when we gave the model a choice?

We recorded [10,752 settings](../results/larch_validation.csv) on 16 validation books. The primary family used observations from the held-out folds, balanced mass and the value of future choices. No finite diffusion width in that family reached 700 of 1,440 validation views. The uniform limit with zero price reached exactly 700. We retained that [choice](../results/larch_choices.csv) and separately selected each control. Two controls could not meet 700 even at their best validation setting.

| Decision rule | Validation successes | Paid reads on 60 books | Joint input tokens | Complete matches |
|---|---:|---:|---:|---:|
| Include future choices, primary | 700 | 12,600 | 1,968,338 | 2,746 |
| Next change alone | 691 | 4,063 | 630,870 | 2,680 |
| Forecast reading all eight | 700 | 11,046 | 1,723,665 | 2,744 |
| Current error per remaining read | 698 | 11,887 | 1,859,578 | 2,747 |
| One batch | 700 | 12,088 | 1,887,466 | 2,744 |
| At most two batches | 700 | 9,027 | 1,407,623 | 2,737 |
| Include each training book in its own fit | 700 | 9,539 | 1,487,488 | 2,741 |
| Earlier two-round score planner | — | 3,952 | 613,992 | 2,701 |

The primary repaired 524 misses and spoiled 142 successes relative to spending nothing on joint reads. Against the earlier planner it improved 80 excerpts and worsened 35. The net increase was 0.83 percentage point [0.22, 1.52], with 3.21 times as much neural input. The immediate forecast missed the required 2,682 by two and still spent more than the earlier planner. [Paired changes](../results/larch_changes.csv) · [Counts by purchase](../results/larch_allocation.csv)

The [10,000 shuffles](../results/larch_shuffle.csv) all gave exactly 2,746. That is inevitable when everyone receives seven reads. At the same joint input a fixed choice could equal the primary. At the same neural arithmetic a mixture of the 1,418 fixed controls could slightly exceed it. None of the twelve reported policy comparisons in either panel demonstrated a robust twofold saving. [Prices and uncertainty](../results/larch_prices.csv) · [Fixed mixtures](../results/larch_mixtures.csv)

At the primary price and in the same four-dimensional space, narrowing from uniform weighting to widths 1, 0.5 and 0.25 gave 2,723, 2,722 and 2,728 successes. The finest version skipped every read for 37 questions. Better numerical resolution cannot be inferred from these counts. Width changes the statistical model and the available evidence changes with it. We verified all selected actions with unpaid replies hidden, including a second pass with missing values substituted for those replies. These are replay costs on repeatedly studied books. They exclude the time to compute the field or run the neural models.
