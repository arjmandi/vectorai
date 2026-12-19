# Let a hard question borrow words

A shared reading budget pays off on groups of questions with very different needs. At the same four average word budgets and with access to both reviewers, complete evidence recovery rose from **40.02% to 41.01%** against a strong mixture of fixed controls. Two qualifications matter. A simpler adaptive schedule also got 41.03%. If the reader needs only one display and can spend the average of all four levels on it, the fixed comparator wins.

[Problem](../ALLOTMENT.md) · [Grid](../ALLOTMENT-GRID.md) · [Audit](../ALLOTMENT-AUDIT.md) · [Opening guarantee](../ALLOTMENT-REPAIR.md) · [Matched competitors](../ALLOTMENT-PRICE.md) · [Proofs, §§132 to 134](../THEORY.md)

## 1. Where the missing evidence went

A diagnostic on 480 questions requiring four paragraphs separates how many **could** fit, how many were both available in the bank of 512 and could fit, and how many the original unreviewed ranking actually showed on the locked path. Where several spans identify the same source, the diagnostic minimizes the cost of covering the requirements.

| Words per answer | Fit somewhere in the book | Fit in the proposed 512 | Displayed |
|---:|---:|---:|---:|
| 256 | 33 | 19 | 1 |
| 512 | 255 | 165 | 5 |
| 1,024 | 442 | 292 | 18 |
| 1,536 | 472 | 313 | 25 |
| 4,096 | 480 | 318 | 64 |

In the title-weighted analysis, about 93% had at least one piece in the first eight and 1.88% had all four there. The mean last required rank was 161 among intact lists. The original 32 proposals contained all evidence 6.95% of the time. Reordering to take the top 32 by the cheap reader raised this to 10.35%. Keeping the original 32 and adding its best 64 other choices raised it to 26.44%. Even perfect scoring within the union cannot fix all these misses if the rest are thrown away. This motivated retaining the entire bank after review and measuring the cost of further changes.

[Diagnostic](../results/allot_sources.csv) · [Per title](../results/allot_sources_books.csv)

## 2. A new reading contract

Group up to 32 simultaneous requests about one book. A group of 32 can spend at most 32,768 words at the 1,024 level. An individual request can use up to 4,096. Earlier source addresses stay visible at every higher level. This contract makes sense for a reading list, joint report or many research questions under one context budget. It is inappropriate for independent customers promised a strict individual allowance.

For each of 64 positions per question we predict the value of the next paragraph. The six heads estimate completion and partial credit, each in terms of direct gain, cumulative value or conditional arrival given what is left. The inputs come from out-of-book predictions on the same 16 fitting titles. We compare three simple scheduling principles.

- Place the next paragraph with the most estimated benefit first.
- Divide the next benefit by word cost. A long passage with little immediate benefit can hold back a crucial later passage.
- Merge adjacent blocks when the later one has higher benefit per word. Choose the most valuable available block per word. The exchange proof gives an optimum for **integrated predicted value** with a uniformly distributed stopping point over the full remaining lists. A discounted block ratio covers exponential stopping. Neither proves optimal truth at one fixed cutoff.

After seeing 58 blank openings among the 1,953 requests at the 256-word level we tried compulsory initial paragraphs. Three requests still lacked a first paragraph. For a group that cannot afford every preferred start, a finite optimization changes the smallest possible number of first choices and breaks ties by minimizing total rank displacement. Substituting the second choice on three questions sufficed with cheap scores. Only one change was necessary with both reviewers. Later gains are attached to the reordered paragraphs as an approximation.

In 68 groups and four budgets there were **zero blanks, retractions, group overruns or individual ceiling violations** after repair. With both reviewers, 885 of 1,953 requests at the 1,024 level used more than 1,024 words, 79 exceeded 2,048 and the maximum was 3,759. The work files use `overflow` for the first count and `repeated` for the second. They measure redistribution. The 2,048 ceiling sensitivity leaves the four-level score at 40.99 / 65.43.

[No-review charges](../results/allot_repair_test_work.csv) · [Both reviewers](../results/allot_both_test_work.csv) · [Opening costs](../results/allot_both_test_proof.csv) · [Continuous ordering](../results/allot_test_continuous.csv)

## 3. Comparison with actual choices

Complete and fractional recovery averaged over 256, 512, 1,024 and 1,536 words, equal weights for 19 primary titles, 1,861 requests. Work includes all 20 titles and 1,953 requests. The reviewed ranking uses both the earlier 32M and 400M readers on the original 32 proposals. This is a **word** allocation experiment. Neither those model calls nor their latency disappear.

| Schedule | No paid reviews, % | With both reviewers, % |
|---|---:|---:|
| Same fixed cap for every question, greedy and locked | 35.64 / 58.22 | 37.82 / 61.03 |
| Open every question, then share remaining words evenly | 35.96 / 59.40 | 38.41 / 62.59 |
| Direct scheduling by estimated density | 38.56 / 62.13 | **41.03** / 65.08 |
| Pooled scheduling with guaranteed opening | 38.45 / **62.43** | 41.01 / **65.46** |

With both reviewers the guaranteed schedule improves complete recovery over the fixed locked reader by 3.19 points [+2.47, +3.97] and fractional recovery by 4.43 [+3.28, +5.77]. Both increase on all 19 titles. Against the direct schedule, the differences shrink to −0.02 [−0.37, +0.31] and +0.38 [+0.20, +0.55]. Compared with the same guaranteed schedule without reviews, buying both adds 2.56 [+1.94, +3.17] and 3.02 [+2.50, +3.55].

Complete recovery by number of required passages with both models rises from 88.58 to 93.25% on one, 47.31 to 51.93% on two, 11.38 to 13.32% on three and 2.58 to 4.04% on four. On four, partial recovery rises from 37.09 to 41.43%. Flexible words help most in absolute complete answers where success was already common. The unresolved four-source case requires much better evidence discovery.

[Original schedule](../results/allot_test.csv) · [Repaired schedule](../results/allot_repair_test.csv) · [Review choices](../results/allot_both_test.csv) · [Title intervals](../results/allot_both_test_diff.csv)

## 4. Give the fixed competitor hindsight

For each metric, five word prices and each ranking, allow fixed depths 1 through 64, fixed prefixes up to 4,096 and fresh greedy filling from the full bank at cutoffs 32 words apart. Add the option of showing nothing. This gives 3,201 controls using cheap forecasts and 6,401 with both additional reviewed rankings. For each stage give the competitor the test costs and test scores. At the actual mean cost, optimize a random mixture of any two controls on their upper concave envelope. It may discard earlier decisions, overspend on a group and choose a different mixture for each metric. It cannot condition its choice on which question arrived. Adaptive competitors are covered separately above.

| Guaranteed plan minus strongest static mixture | Complete gain, points | Fractional gain, points |
|---|---:|---:|
| No reviewers, matched by stage | +0.12 [−0.54, +0.36] | +0.18 [−0.39, +0.50] |
| Both reviewers, matched by stage | **+0.99 [+0.45, +1.12]** | **+0.84 [+0.40, +1.12]** |
| No reviewers, one answer at the pooled mean | −1.79 [−2.67, −1.40] | −2.43 [−3.33, −1.92] |
| Both reviewers, one answer at the pooled mean | −0.62 [−1.30, −0.42] | −1.45 [−1.92, −0.99] |

At an actual mean of 1,021.62 words on the 1,024 screen, the reviewed version scores 44.74% complete against 43.09%, a gain of 1.65 points [+0.78, +1.83]. The four-stage gain survives every single-title deletion. Combining all levels into a **single** comparable answer at 829.52 words removes the need to serve useful early views and reverses the comparison. This uses the mean across the four displays, never their sum.

Intervals are paired percentile summaries from 5,000 resamples of the primary titles with the cost-only title bundled with its designated partner. The optimistic static competitor is reoptimized inside every sample. Optimal mixtures can switch when a title is repeated, making intervals asymmetric. This is exploratory work on a reused panel. The gain is specific to the stated reading contract.

[All mixtures, costs and intervals](../results/allot_hull_test.csv) · [Underlying points](../results/allot_hull_test_points.csv.gz) · [Next test of ranking](RACE.md)
