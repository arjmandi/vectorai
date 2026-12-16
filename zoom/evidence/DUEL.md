# Settling a one-unit difference

**A three-coordinate scan left just two possible answers on a simulated million-position record.** Checking 1,290 entries around those answers was enough to prove the winner. The previous scan with twice as many coordinates could not certify it on its own. On real short paragraphs the primary method achieved 1.715× against the fastest tested direct comparison including probability preparation, below the twofold goal.

[Plan](../DUEL.md) · [Earlier calculation](DICE.md) · [Proof of the shortcut](../THEORY.md#691-when-a-single-posterior-peak-is-sufficient) · [Elimination and exact repair](../THEORY.md#692-recovering-a-close-decision-from-small-neighborhoods) · [Rebuild](../REPRODUCE.md#hn-resolve-the-remaining-contenders)

## How it works

The same short answer can occur in two parts of the text. If one location has almost the same probability as the other, a bound on each approximate answer might leave the order uncertain. Instead of recomputing every score, first find the highest guaranteed lower bound. Keep only answers whose upper bounds can reach it. At each length check the first two places. Often this eliminates all possible answers of that length or leaves just one. Only the remaining lengths with two or more contenders require another scan.

For a proposed answer, each possible true quotation contributes in proportion to its number of shared positions. A non-overlapping quotation contributes zero. The exact comparison therefore needs only the neighborhoods of the survivors. We retain access to the original integer probabilities for these checks. Among many nearby survivors a shared local table can avoid repeating work. An additional shortcut accepts a candidate with over 80% of all probability units. This sufficient condition follows from a bound on the change in overlap, independent of the paragraph's length.

## The full cost on real paragraphs

The three-coordinate method with the mass shortcut was the primary choice. All procedures ran on the same 3,072 opening paragraphs at score strength one. Probability construction took 57.30 ms for the 12,988,812 alternatives. Times below include this amount. Every final interval matched the exact integer answer. These are medians for the numerical calculations, excluding the network and any subsequent reading.

| Method | Accepted by mass | Questions needing exact local scores | Candidates rechecked | Total |
|---|---:|---:|---:|---:|
| Unweighted coverage, with shortcut | 590 | 2,482 | 1,397,425 | 1,813.18 ms |
| Direct rounded coefficients | 0 | 0 | 0 | 275.60 ms |
| Direct with shortcut | 590 | 0 | 0 | 255.23 ms |
| Balanced interpolation at three, with shortcut | 590 | 2,414 | 122,747 | 239.64 ms |
| **Field at three, with shortcut** | **590** | **968** | **6,375** | **148.82 ms** |
| Field at three | 0 | 970 | 6,384 | 140.29 ms |
| Field at four | 0 | 171 | 374 | 143.80 ms |
| Field at six | 0 | 7 | 14 | 150.24 ms |

In the primary test the 6,375 contenders required 4,884,705 posterior entries. Without the shortcut, six coordinates needed just 9,358 entries for seven pairs. Far fewer local checks still cost time up front. The previous six-coordinate algorithm with full fallback finished in **138.60 ms** in this run. The local strategy lost to it on ordinary inputs. One reason is that mass screening and gathering the remaining questions incur extra costs. Another is that only seven questions need any correction at six coordinates.

At strengths one half, one and two, the primary rule's ratios against the best tested direct computation were 1.300, 1.715 and 1.668. Each direct comparison includes the unweighted coverage rule with local repair, the exact calculation and the rounded direct matrix with and without the shortcut. Each numerical plan was run three times, with the original masses rebuilt separately. The process had a single low-priority CPU thread alongside a separate story experiment. The 72 methods and settings include duplicates. This comparison concerns one step of answer selection. The final answers inherit all the [earlier accuracy limitations](DICE.md#did-the-words-improve).

[Measured bills and count checks](../results/duel_trial.csv) · [Common probability cost, exact and previous baselines](../results/duel_baseline.csv)

## When do the local checks matter?

To test the difficult case, put two separated intervals in an integer distribution with a nearly uniform background. The higher one has just one more unit out of 33,554,431. The [independent analytic result](../THEORY.md#690-a-separated-pair-of-long-record-maxima) specifies the winner. Every approach recovered this location exactly. These experiments start with integers already present, and include both screening and the final exact decision.

| Positions | Limit | Survivors at six | Entries inspected locally at six | Three coordinates | Six coordinates | Direct |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 30 | 2 | 1,290 | 0.78 ms | 0.88 ms | 1.89 ms |
| 65,536 | 30 | 2 | 1,290 | 11.61 ms | 13.70 ms | 31.74 ms |
| 1,048,576 | 30 | 2 | 1,290 | 183.13 ms | 215.33 ms | 529.38 ms |
| 65,536 | 128 | 2 | 24,448 | 57.29 ms | 53.13 ms | 480.72 ms |
| 65,536 | 512 | 2 | 392,704 | 5,144.00 ms | **208.41 ms** | 6,954.50 ms |

At the largest length limit, three coordinates left 27,316 contenders. Repeated access to more than 5.8 billion entries erased much of the saving. Six coordinates left just two. Direct rounding also left those two, after a much more expensive scan. The resulting 33.4× ratio in this one constructed example depends on the maximum answer length, the chosen pair of scores and this implementation. A direct method targeting only this known synthetic pattern could use its formula instead. At the two smaller length-30 conditions we report medians of three. Other synthetic times are single measurements.

The integer checker was also tested on every nonempty assignment of masses zero, one or two to six legal intervals in a three-position document. Those 728 tests include tied optima. Further checks cover multi-question batches, long answers, the strict mass threshold, tampered bounds and initial zero-mass cases.

[All 30 scale comparisons](../results/duel_scale.csv) · [Screen and accumulation](../native/duel.cpp) · [Exact comparison](../src/duel.py)
