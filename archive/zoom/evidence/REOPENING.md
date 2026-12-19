# Let a difficult question buy more than three reads

**A common budget preserved the full reader's choice far more often at nearly identical elapsed time.** With three reads on average, the new policy changed 16 of 10,000 winning source addresses. The control allowing three per question changed 379. The largest user-visible difference was on the 140 cases where the correct source was below rank three in the inexpensive estimate. The two systems had almost the same answer F1 overall.

[Problem](../REOPENING.md) · [Model choice](../REOPENING-FIT.md) · [Live contract](../REOPENING-LIVE.md) · [Derivation](../THEORY.md#200-when-allocating-several-reads-is-a-linear-problem)

## Why it works when it does

Open the inexpensive ranking's leader. Keep all seven remaining sources eligible. Predict the probability that each would be the winner of the complete eight-read reader given the first response. Suppose the score of an opened passage is fixed and one deterministic tie rule orders all passages. The same winner is returned if and only if that passage was purchased. The winning events are mutually exclusive. The gain from purchasing a set in the next round is therefore the **sum** of its members' conditional winning probabilities, even when their scores are dependent.

This supports allocating the next calls across many questions by ranking probabilities. It does not show that the learned forecasts are accurate or that a correct answer is the winner. It does not justify adding probabilities for the event that *all* sources of a multi-part answer are present. That event is different.

## Replaying a fixed table of responses

On [10,570 familiar questions](../results/reopening_test.csv), after conditioning on the first purchase, the three-read policy recovered 10,564 original winners. Without that feedback it recovered 99.14%. We let a query-independent rival draw a lottery over 633 fixed alternatives and optimize each outcome separately, including inside the resamples.

| Outcome | Adaptive | Best static mix at the same mean calls | Difference in points, adjusted interval |
|---|---:|---:|---:|
| Same winning source and span | 99.94% | 96.52% | +3.42 [+2.82, +4.04] |
| Answer F1 | 83.46 | 83.71 | −0.26 [−0.66, −0.11] |
| Source hit | 88.27% | 88.96% | −0.69 [−1.26, −0.46] |

The mix can change with the outcome. These [5,000 paired resamples](../results/reopening_test_hull.csv) show exactly why copying a reader and answering well must stay separate. At four mean calls, the replay preserved every winner. On [3,000 adversarial questions](../results/reopening_adv.csv), the same three- and four-read policies changed 298 and 114. At three, even exact imitation would preserve many errors. The adaptive reader itself scored 25.76 F1.

## Fresh service with a new packing order

Both three-read methods observe the first reply. One spends the next two calls on every question. The other shares the remaining calls within each arrival block. Count the collection write, all cheap views, forecast, actual full checks and formation of the answer. Each arm starts from the same raw strings. Each pays its own overhead. The 10,000 distinct questions are a subset of the previous workload, with a different processing order.

| Rule | Seconds | Addresses changed vs eight | Answer F1 | Difficult F1 |
|---|---:|---:|---:|---:|
| Eight calls | 283.55 | 0 | 83.41 | 42.69 |
| Three per question with feedback | 132.08 | 379 | 83.49 | 21.23 |
| Two on average | 103.80 | 101 | 83.61 | 41.33 |
| Three on average | 132.27 | 16 | 83.46 | 42.69 |
| Four on average | 165.10 | 3 | 83.42 | 42.69 |
| Earlier 128-token rule | 47.56 | 1,529 | 83.71 | 20.51 |

The [fresh three-read comparison](../results/reopening_live_test.csv) gave a time ratio of **2.14× [2.13, 2.16]** against eight. The [change audit](../results/reopening_live_test_matches.csv) counted 14 different sources and two more differences in position. Answer F1 rose on eight and fell on two. The [paired timing](../results/reopening_live_test_diff.csv) is from this machine. A useful accuracy advantage on a selected group does not meet the twofold goal against a stronger direct system. The three changes at four invalidate an exact live reproduction claim.

## What the huge grid measured

Vary $t$ in the affine score $p_i+1.5 z_i+2t u_i$. Here $p_i$ is retrieval score, $z_i$ is full reader strength, $u_i$ is the inexpensive estimate. A pair of lines can swap order at most once. Between swaps a passage spends a predictable fraction of the interval among the top results. The [grid calculation](../THEORY.md#202-counting-a-quadrillion-grid-cells-without-reading-each-one) counts midpoint cells on each side of the swap directly, including exact ties.

At $2^{48}$ midpoints, or **281,474,976,710,656** cells per path, the observed-score calculation used 126,276 constant runs over 10,570 requests. The conditional score model used 7,410,919 runs. In the [timing table](../results/reopening_test_grid.csv) these took 0.021 and 1.136 seconds respectively after input preparation. The direct computation agreed on the smaller grids that we actually enumerated. The large grid is a mathematically counted set of locations, not an image we materialized. Refining this integral cannot add an unobserved statement to a book.

The next question is whether a small survey can [control the number of discrepancies on a new collection](WITNESS.md).
