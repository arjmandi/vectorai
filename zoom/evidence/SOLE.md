# Can we protect evidence that matters to just one claim?

**A clear tradeoff, and a partial repair.** On the [shared display](SHARED.md), planning the whole menu at once helped when several claims needed a common quotation. It hurt when a claim needed only material no other claim used. A change to what we reward recovered over half the loss. A faster solver for an independent model got essentially the same overall score.

[Diagnostic](../results/sheet_transfer.csv) · [Plan after seeing the tradeoff](../SOLE.md) · [Numerical follow-up](../SOLE-CHECK.md) · [Proofs](../THEORY.md#284-the-fraction-of-statements-that-reuse-evidence) · [Reproduction](../REPRODUCE.md#bh-what-if-a-quotation-benefits-just-one-statement)

## Why the first gain was fragile

The encoder processes 17 known statements about a document together. Each gives a verdict. They share one increasing set of whole quotations at 112, 256 and 512 words. A success needs the correct verdict and every marked span in view. Average the three verdict-and-evidence scores equally over 1,188 mentioned statements in 123 documents. The public benchmark supplies the statements, source boundaries and reference marks. This display objective is our own. We call a case *unique* when none of its marked spans serves any other statement. It can require multiple spans.

| Evidence | Statements | Split, merge, refill | Plan together | Difference and paired 95% interval |
|---|---:|---:|---:|---:|
| At least one shared mark | 709 | 42.74% | 48.28% | +5.55 [+3.76, +7.46] |
| Only unique marks | 479 | 46.76% | 41.41% | −5.36 [−7.00, −3.85] |
| All | 1,188 | 44.36% | 45.51% | +1.15 [+0.17, +2.18] |

At fixed group performance, the joint rule loses its advantage when less than 49.13% need shared evidence. Here it was 59.68%. This is a sensitivity calculation. A different menu may also change the two group results. The directions repeated with both the public and lexical readers relative to the **same split**. Each had selected a different direct planner in the original comparison.

## What the equation changes

Keep the original probabilities, three-way predictions and word budgets. For each statement, estimate the chance that no other question needs each of its possible marks. Under a working assumption of independent competitor use across positions, multiply these chances along each possible marked set. One backward scan computes the new law of sets conditional on having no competitor. It has the same two-state structure as the original. The [derivation](../THEORY.md#285-a-change-of-probabilities-for-evidence-needed-by-one-statement) gives the probability of a unique case and the solution of the corresponding differential equation over distributions. The assumption can fail for neighboring sentences. Neither the reader nor the planner knows the true partition.

A complete, correct answer earns one unit of predicted reward. An answer expected to have unique evidence earns an additional half unit if completed and correct. This weight and those of the controls were [chosen](../output/sheet/sole.json) from [61 development documents](../results/sole_scores_shared_dev.csv). The [probability estimates](../results/sole_brier_shared_test.csv) had mean squared error 0.1457 against 0.2409 for the development proportion. Independent spans scored 0.1460. The estimated mean was 42.01% versus 40.32% observed.

| [Display rule](../results/sole_scores_shared_test.csv) | Unique | Shared | Overall |
|---|---:|---:|---:|
| Split before merging | 46.76 | 42.74 | 44.36 |
| Original joint planning | 41.41 | 48.28 | 45.51 |
| Choose former two whole plans with probabilities 0.48 and 0.52 | 43.98 | 45.62 | 44.96 |
| Additive share of expected counts | 41.75 | 43.86 | 43.01 |
| Reweight only the statement | 44.19 | 46.50 | 45.57 |
| Reweight the possible sets assuming independent markers | 44.54 | 46.64 | 45.79 |
| **Reweight sets, linked markers** | **45.02** | **46.45** | **45.88** |
| Double credit for unique cases | 46.83 | 44.15 | 45.23 |

The [two planned tests](../results/sole_diff_shared_test.csv) used 97.5% paired intervals, 5,000 document draws. The new reader improved on joint planning by 3.62 points [+2.20, +5.08] on unique cases. It improved on splitting by 3.71 points [+1.68, +5.83] on shared cases. It met the two-point compromise target and stayed within one point of both overall. Compared with the **stronger** planner for each group it still lost 1.74 and 1.83 points, respectively. Relative to the original joint rule it gained 0.36 points overall [−0.35, +1.08]. The difference versus independent spans was +0.08 [−0.41, +0.53]. Differences use unrounded scores.

The new rule scored 24.58, 45.45 and 67.59 at the three caps. The original joint rule scored 23.91, 45.03 and 67.59. On the 109 less overlapping documents the overall result was 45.97 against 45.72 for joint, 44.63 for split and 45.94 for the independent variant. The same choice of weight also reached both group targets with the [public reader](../results/sole_diff_external_test.csv) (+3.13 and +5.74) and [lexical reader](../results/sole_diff_lexical_test.csv) (+2.99 and +4.04). They ran on these same documents. This is exploratory evidence of a tradeoff and an intervention. No new claims or documents were held back from the first study. The intervals condition on the chosen rules and exclude the cost of discovering the problem.

## The direct comparison got much cheaper

With independent marks, log gains add across sites. The [specialized solver](../THEORY.md#286-all-forced-prices-for-an-independent-evidence-law) uses one forward and one reverse knapsack scan to bound the price of forcing each decision. We timed it against the general solver using the **same independent model**, same search cap and same display contract. The 513-node allowance applies per level. Two alternating passes over all 123 documents included construction of the tilted laws and planning. They exclude scoring documents, checking outcomes and native compilation. Paired intervals resample documents.

| [Source scores](../results/sole_wall.csv) | General, seconds | Specialized, seconds | Ratio with 95% interval | Views changed / 369 |
|---|---:|---:|---:|---:|
| Shared | 14.26 | 3.44 | 4.14 [3.28, 4.69] | 0 |
| Public | 14.53 | 3.76 | 3.87 [3.23, 4.36] | 0 |
| Lexical | 19.68 | 4.44 | 4.44 [3.51, 5.16] | 0 |

All 1,107 displays matched the original independent planner. In a separate [repair](../results/sole_repair.csv), raising search limits resolved the 3 development and 8 test gaps across **all** originally limited methods without changing a single displayed location. On the main encoder, spending only one search node averaged 0.190 seconds but changed 187 views, leaving 358 bounds open. The [one-node result](../results/sole_check_score.csv) was 44.58% compared with 45.79% for the independent planner and 45.88% for the linked version. The gain for linked versus one node was [1.29 points](../results/sole_check_diff.csv) [+0.65, +1.92] at 95%. Speeding up planning has limited impact when obtaining the underlying forecasts dominates the bill.

**Use.** Keep the extra credit for unique evidence when neither type of question should be sacrificed. For a cost-sensitive system on this workload, start with the simpler independent model and its specialized solver. The experiment gives little reason to pay for adjacent dependence here.
