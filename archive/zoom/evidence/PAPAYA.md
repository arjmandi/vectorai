# Can we keep a difficult case from consuming the whole reading budget?

**Limiting each question to two purchases lifted answer F1 from 79.63 to 84.37 at the same total cost in reads.** This prespecified comparison met the three secondary quality averages on the second queue but fell 0.77 points below the answer threshold. It also missed a hard-case threshold on the first queue. The original and selected policies both failed at the target cost.

[Path contract](../PAPAYA.md) · [Decision rule](../PAPAYA-ORDER.md) · [Small numerical correction](../PAPAYA-PRECISION.md) · [Proof](../THEORY.md#980-how-to-price-every-prefix-without-using-future-replies) · [Scores](../results/papaya_check_scores.csv) · [Uncertainty](../results/papaya_check_paired.csv) · [Fixed mixtures](../results/papaya_check_costs.csv)

## What changes after the first read?

A reader proposes an answer from a compact model and estimates its risk under two forecasts about which passage is correct. One forecast sees the first locator, the other does not. Every question keeps all eight actual search candidates. The queue visits the highest risks first. A purchase can change the next candidate and the decision to continue. If the budget runs out, the reader returns the best answer in the purchased prefix or its original compact response when there was no purchase.

The schedules matched the original [independent reader](PEAR.md) at every earlier opening. We perturbed the replies outside the visited path and verified that all paths stayed unchanged. The new comparison also lets a fixed-depth reader choose a different next passage after seeing a reply. All 36,593 visited prefixes across 14 second-queue continuations matched their corresponding forced-depth versions. This adds 112 strong alternatives to the [54,404 earlier fixed entries](QUINCE.md). The cheapest one-point mixture still costs 1.5016 reads. The strict one improved from 1.7693 to 1.7445.

## Exactly 1,536 purchases on 2,048 questions

| Policy | First reads | Subsequent reads | F1 | Source % | Low search F1 | Low locator F1 |
|---|---:|---:|---:|---:|---:|---:|
| One-point requirement | — | — | 85.15 | 91.24 | 58.29 | 50.72 |
| Primary | 681 | 855 | 79.63 | 92.58 | 67.85 | 64.76 |
| Selected on tuning | 759 | 777 | 80.81 | 92.33 | 66.55 | 62.29 |
| At most three | 981 | 555 | 82.85 | 92.68 | 65.32 | 53.38 |
| At most two | 1,184 | 352 | 84.37 | 92.68 | 63.84 | 55.17 |
| At most one | 1,536 | 0 | 83.42 | 90.28 | 57.99 | 41.28 |

The primary required 3,142,272 processed token positions across all layers of paid reads. The two-read cap used 3,143,676, with 603.58 million attention pairs versus 610.44 million. These totals exclude compact proposals, routing and service costs.

## Which differences survive uncertainty?

The best fixed mixture at this work scored 81.68. The primary lost **2.05 points [−4.38, −0.67]**. Selecting on the first queue among 145,152 settings gave a loss of 0.87 [−3.14, 0.56]. The two-read cap gained **2.69 [1.24, 3.50]**, gained 4.12 [3.20, 5.11] over random question order, and gained 5.36 [3.74, 7.02] over randomly reassigning the same depths. All comparisons use 10,000 paired article draws.

On the first queue the same cap gained 2.51 [1.40, 3.41] at matched cost. But the 26 low-locator cases there scored only 57.09 versus a required 66.20. On the second queue, relative to eight reads the 27 such cases gained 3.45 points [−18.33, 23.54]. The large interval prevents a claim of reliable protection. The primary equilibrium's advantage over its direct alternative was 0.52 [−0.26, 1.24]. This experiment demonstrates an effect of allocating reads. It cannot establish a contribution from the differential equation or a gain on a new collection.

The first queue's labels helped fit some source predictors. The second queue is familiar from earlier comparisons. The two-read cap was among the specified alternatives and stood out after inspection. Use the full denominator in follow-ups. A new method has to decide whether the next purchase is better spent on this request or on an unopened one.
