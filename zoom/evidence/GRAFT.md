# Let a complete small reader decide when to ask for help

**At half the transformer work, exact F1 rose from 61.05 to 70.23 on 1,959 questions.** The larger reader alone scored 71.45. Using both on every question reached 72.56. The strongest fixed mixture at the same allowance scored 68.65. Our particular way of deciding whom to ask for help performed about as well as several simpler ones.

[Design](../GRAFT.md) · [Derivation](../THEORY.md#551-value-of-a-switch-when-two-readers-disagree) · [Test scores](../results/graft_scores.csv) · [Reader comparisons](../results/graft_static.csv) · [Intervals](../results/graft_effects.csv) · [Replicate](../REPRODUCE.md#fa-start-with-a-complete-small-reader)

## What changed?

The previous [depth experiment](RUNGS.md) asked the first four layers of a large network to decide if they needed the next four. That early reader got just 35.41 F1. The [smaller endpoint reader](ENUMERATION.md) could finish twelve layers with less arithmetic, because its hidden width was 384 instead of 768. Its starting score was 67.35. When it needed help we paid for every layer of the larger [count reader](TALLY.md) in addition to that first pass. We then used both forecasts to score individual names and the possibility that no answer was present.

We [locked 59 purchase plans](../results/graft_lock.csv) before opening the larger validation outputs in this analysis. The primary one escalated 594 questions. Both runs covered the entire passage with overlapping windows when needed. The [cost ledger](../results/graft_charges.csv) charges actual unpadded window lengths, including quadratic attention. The primary bill was 12.81 trillion multiply-adds for the small reader plus 11.47 trillion for the larger one. Reading everything with just the larger model cost 48.56 trillion. This replay leaves out padding, decision overhead and memory transfers. The timing question is open.

## How much work bought the same answer quality?

| Work relative to the large reader | Escalations | Best fixed mixture | Adaptive F1 | Best with advance knowledge of answers |
|---:|---:|---:|---:|---:|
| 34.98% | 265 | 67.82 | 68.65 | 74.39 |
| 39.98% | 379 | 68.10 | 69.16 | 75.89 |
| **49.99%** | **594** | **68.65** | **70.23** | **76.61** |
| 62.47% | 848 | 69.34 | 71.42 | 76.61 |
| 74.96% | 1,113 | 70.04 | 71.69 | 76.61 |
| 87.49% | 1,385 | 70.74 | 72.13 | 76.61 |
| 99.97% | 1,622 | 71.45 | 72.35 | 76.61 |

The [fixed comparison](../results/graft_frontier.csv) can choose from 23 settings using true aggregate validation performance. At half work it would use the full count model on 32.07% of requests and the small model on the rest, chosen independently of each question. The last column allows a different choice on every question after the answer key is known, but only between the small answer and the fused pair's answer. It even allows a fractional last purchase. It says that routing still matters. It does not show how to do it.

The half-budget advantage over fixed mixtures was **+1.58 points [0.35, 2.66]**. Against the previous depth rule at 49.76% of these same operations it was **+9.17 [6.55, 11.81]**. The comparison with the full count model was **−1.22 [−2.96, 0.55]**. The prespecified one-point retention test failed. The estimated difference at 62.47% was just −0.03 points. All limits here use 10,000 paired resamples of 1,941 passage groups, with an adjustment for twelve comparisons. They condition on the existing allocations. This follow-up reuses the expanded MultiSpanQA public validation split. It establishes no private-test ranking.

## Which questions benefit?

| Group | Questions | Escalated | Small | Adaptive at half | Full count | Both on all requests |
|---|---:|---:|---:|---:|---:|---:|
| All | 1,959 | 594 | 67.35 | 70.23 | 71.45 | 72.56 |
| Multiple answers | 653 | 223 | 67.99 | 70.72 | 70.20 | 72.49 |
| Unseen passages | 1,691 | 519 | 66.60 | 69.39 | 70.70 | 71.77 |
| Multiple, unseen | 525 | 190 | 66.36 | 69.07 | 68.34 | 70.87 |

The [released specialist](DIAGONAL.md) still led on multiple-answer questions at 74.90. The budgets apply to each queue of 512, with its shorter tail, rather than to each subgroup. Repeating the half-budget decision with groups of 32, 128 and all 1,959 yielded 70.22, 70.33 and 70.22.

## Did we learn to value a second opinion?

The old and new models can be confident of different answers. We learned to predict both the later model's value for changing an answer and the earlier model's objection to changing it. The [reserve of 1,574 questions](../results/graft_tilt.csv) gave a weight of 9.45% to the objection. With the larger reader's scores in hand, its estimate of total improvement across prices on validation fell from 218.41 to 170.22 units under this adjustment. The answer key gave 165.64. On the [594 purchases](../results/graft_reliability.csv), the corresponding figures were 114.95, 91.69 and 85.54. The 1,365 skipped requests still offered 80.10 units. A unit here measures hits net of the price of showing an answer, averaged over prices from .20 to .50.

Before paying, we can only **predict** these values. The discount did little for that ranking. Predicting the later model's value alone gave 70.30 F1 and directly predicting the signed gain gave 70.49. A variance rule gave 70.27. None of their adjusted differences with 70.23 excluded zero. The same 594 purchases using an untrained average of the readers gave 70.16, and simply switching models gave 69.97. The largest advance came from changing the first reader.

## What happens as the user zooms?

The [three displays](../results/graft_views.csv) showed 2,273, 2,449 and 2,786 names. [No previous quotation moved or disappeared](../results/graft_expansions.csv). Of the first 176 additions, 81 matched. Seventeen sets became correct and 17 previously perfect sets were spoiled. Of the next 337 additions just 89 matched. Ten sets became correct and 51 were spoiled. Perfect sets went from 1,208 to 1,208 to 1,167. A stable display still needs a way to warn the user when added detail is doubtful.
