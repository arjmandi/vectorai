# How many reviews are indispensable?

An exact answer is possible for a useful subproblem. **Even an auditor who knows which reviews to buy in advance needs 42.85% of the tokens to certify a particular 1,024-word display and 65.15% for a four-level reading.** This rules out a fourfold token reduction at identical selection for the chosen law, costs and independent uncertainty. It does not impose that limit on new models or on statistical guarantees.

[Problem and prior work](../ADMISSIONS.md) · [Grid](../ADMISSIONS-GRID.md) · [Decision rule](../ADMISSIONS-READOUT.md) · [Proof, §§124 to 126](../THEORY.md) · [Reproduction, T](../REPRODUCE.md)

## 1. What must be proved

There are 512 possible paragraphs and up to 32 can be reviewed. The reader traverses a priority order, admitting paragraphs that fit and skipping oversized ones. It eventually presents the chosen paragraphs in book order. In the progressive case earlier selections stay. Changes in rank inside a stage can be harmless.

For each outsider that fits initially, ask how many words we can guarantee will enter **before** it. This must strictly exceed the free budget minus the outsider's length. If the test fails, give the outsider its highest allowed priority and every new entrant its lowest. That produces a witness against the purported set, possibly through an earlier admission of some other outsider. If it passes for all outsiders, the first one to enter would contradict the inequality. The induction extends to the next level. This exploits the fact that the desired entrants together fit. It avoids enumerating possible orders.

For any fully scored selection, the two possible states of the outsider, paid or unknown, give two covering constraints. A review can force several precedence relations at once. Minimizing the fee gives a sharp hindsight certificate. The online version proposes a set with predicted replies, buys the corresponding proof, tests actual bounds and repeats. It needs at most one round per available review. A correct prediction of all replies obtains the hindsight optimum in one purchase. There is no general promise of that performance under wrong predictions.

The earlier unrestricted relative-score reviewer changes multiple positions when it reads one passage. To get independent intervals we built a **different** reader. A frozen table maps a possible response at one site to a score. We integrate over hypothetical values at the others before purchase. The chosen blend uses 10 possible responses per site, a conditional estimate with 16 Sobol points mixed equally with a local forecast, radius 0.75 around a central logit and temperature 0.5. Exactness concerns the fully evaluated table. The sensitivity grid measures what the change cost.

## 2. Certificate costs on all 1,953 questions

The denominator is 11,372,671 review tokens for each display contract, including every title. Each online column gives the percentage purchased. A batch of four limits the number bought together per question. Rounds count sequential dependencies, which can dominate runtime even when token cost is low.

| Display | Hindsight minimum | One priority at a time | At most four | Predicted minimum in waves | Mean rounds for these three |
|---|---:|---:|---:|---:|---|
| One 1,024-word view | 42.85 | 45.96 | 49.48 | 52.67 | 16.71 / 5.06 / 1.81 |
| Four locked levels | 65.15 | 68.47 | 70.07 | 73.25 | 24.14 / 6.63 / 1.74 |
| Four fresh selections | 68.02 | 70.93 | 72.70 | 75.81 | 25.06 / 6.83 / 1.68 |

A single priority at a time gets within 7.3% of minimum cost for one view. The wave method spends 22.9% above minimum but needs at most four rounds on this panel. Every one of 15 policies over three contracts returned the fully paid selections. For 480 sampled instances a separate mixed integer optimizer attained the same **fee**. Five masks differed. Both masks and the greedy certificates survived explicit worst-case tests. These are replay checks with stored model replies. The seconds in the table files exclude live neural inference.

[Work by book](../results/admission_test_work.csv) · [Effort](../results/admission_test_effort.csv) · [Review masks](../results/admission_test_proofs.csv) · [Independent integer solves](../results/admission_test_independent.csv)

## 3. Price of bounding the model

The 19-title primary comparison covers 1,861 questions. The first score is complete evidence recovery and the second is the fraction of marked paragraphs recovered. Both use equal title weights. Four levels give equal weight to 256, 512, 1,024 and 1,536 words.

| Reader | Single, % | Four locked levels, % |
|---|---:|---:|
| Unreviewed fragment model | 41.01 / 65.29 | 35.64 / 58.22 |
| Earlier quarter-budget blend | 42.04 / 66.93 | 36.31 / 59.26 |
| Fully reviewed blend | 42.91 / 67.61 | 37.93 / 61.12 |
| Certified bounded reader | 41.21 / 66.35 | 36.72 / 59.86 |

The certified reader loses **1.70 points** of complete recovery versus the full blend on one display, paired title interval [−2.33, −1.09]. The four-level loss is 1.21 [−1.62, −0.84]. Both point estimates miss a one-point allowance. Against the earlier quarter rule the respective differences are −0.83 [−1.46, −0.07] and +0.40 [+0.04, +0.78]. Recomputing levels independently raises the certified score to 37.55 / 61.24 but drops earlier paragraphs. Relaxing the clipping and using temperature 1 raises the single score to 42.25 / 67.08 while raising the minimum cost to 83.04% and the wave cost to 86.13%.

This separates three obstacles. Some decisions intrinsically require many reveals. Serial work has a latency cost. Making decisions easier to prove can also make them worse. For the next design we changed the training objective on the entire list and the way the **reading budget** is shared, leaving this exact result as a cost diagnostic. The same test books were previously inspected, so intervals here are exploratory.

[Scores](../results/admission_test.csv) · [Paired differences](../results/admission_test_diff.csv) · [Earlier review study](BIDS.md) · [Next model](RACE.md) · [Shared budgets](ALLOTMENT.md)
