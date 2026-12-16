# Can we move the same reading rule to new questions?

**On 10,570 SQuAD questions we needed 1.87 reads, compared with a proved minimum of 5.94 for the tested fixed choices at the same four quality requirements.** On 3,000 adversarial questions this margin shrank to 4.16 versus 4.60. The adaptive rule also failed the adversarial uncertainty test. We cannot claim a twofold reduction across collections or a one-read policy on either. The unit is a paid passage evaluation. We have yet to time these decisions with the models running.

[Original design](../CROSSING.md) · [How the rule works](CHIME.md) · [Other ways to use the observations](FUSION.md) · [Subsequent analysis plan](../CROSSING-COST.md) · [Reproduce the two tests](../REPRODUCE.md#hb-transfer-the-frozen-prices-and-explain-the-cost-difference)

## What we transferred

For each question a retriever proposes eight passages. A cheap reader proposes an answer from each. The acquisition rule estimates how promising each candidate is as the **human source**. This method used 1.698 reads in a secondary comparison on 30,000 prior examples. Here we selected it in advance as the primary test. No decisions were fitted to these new results. Both collections appeared in earlier work on other methods.

A candidate gets extra weight if it comes after the first three in the original retrieval or after the first three in the cheap order. The bonuses were 2 and 32. The reader always pays for the highest weighted candidate first. Each paid response gives a new estimate of how likely that passage is to be the source. We convert the estimates into the earliest time in a [competition between passages](../THEORY.md#664-turning-one-paid-answer-into-a-time-and-checking-whether-the-model-fits). We continue while the expected immediate benefit of the next passage exceeds $2^{-7/4}$, about 0.297. Among purchased replies the existing reader score decides which answer to return. The annotation is never available to that decision.

We committed 44 sets of purchases for each collection before scoring them. The independent implementations picked the same ordered addresses in all 13,570 cases. Both the free and the expensive spans were rescored at all eight positions. The 217,120 pairs of exact-match and token F1 grades matched the stored 32-bit values. The largest F1 rounding difference was below 0.000000029. Collection sizes and costs include questions where the correct answer's paragraph was missing.

[Input and action hashes](../results/crossing_service.csv) · [Order and cost receipts](../results/crossing_actions.csv) · [Question and span audit](../results/crossing_audit.csv)

## First comparison, matched quality

We require answer F1, correct paragraph rate, late F1 and hard F1 each to be within one percentage point of buying every passage or better. The late group has the annotated paragraph after rank three in the retrieval. The hard group has it after rank three in the cheap ordering. These groups overlap. The stricter test uses the lower first percentile of 10,000 paired article resamples separately for each change.

| Measure | SQuAD 1.1 development | AdversarialQA |
|---|---:|---:|
| Questions / article groups | 10,570 / 48 | 3,000 / 21 |
| Late / hard questions | 440 / 153 | 234 / 174 |
| Exhaustive / adaptive F1 | 83.44 / 83.93 | 24.98 / 25.41 |
| Same paragraph and span as exhaustive | 95.79% | 91.80% |
| Mean paid reads, 95% interval | 1.868 [1.711, 2.024] | 4.165 [3.925, 4.378] |
| Mean paid tokens, adaptive / full | 334 / 1,493 | 755 / 1,484 |
| Stopped after one / read all eight | 8,009 / 361 | 1,006 / 634 |
| Change in F1, lower 1% endpoint | +0.487, +0.152 | +0.427, −0.124 |
| Change in correct paragraph | +0.681, +0.167 | +2.000, +1.132 |
| Change in late F1 | +2.463, −0.540 | −0.004, **−1.719** |
| Change in hard F1 | +1.526, −0.772 | −0.018, **−2.056** |

Both mean comparisons passed. Only SQuAD passed the four stronger quality checks. The cost upper endpoints were 2.054 and 4.416, each above one. The articles overlap across collections. All 21 adversarial source title labels also occur in SQuAD, as do 407 of 416 distinct adversarial source paragraphs. No normalized question string occurs in both. We report the two separately.

**How many reads could a fixed plan save?** Choose any of the 27 combinations of depth zero through eight and three orderings before seeing the request. Allow arbitrary random mixtures, even selected with the answers available. Minimize mean reads while satisfying all four sample quality limits. The [exact certificate](../output/crossing-fixed.json) finds these optima.

| Collection | Cheapest fixed mixture | Fixed reads | Adaptive reads | Ratio |
|---|---|---:|---:|---:|
| SQuAD | 0.91% retrieval 1, 1.67% cheap 5, 97.42% cheap 6 | 5.938 | 1.868 | **3.18×** |
| AdversarialQA | 16.31% retrieval 4, 30.17% cheap 6, 53.53% predicted winner 4 | 4.603 | 4.165 | **1.11×** |

The late and hard losses bind at one point for both mixtures. Every probability in the proof is a rational number. The table rounds the shares. To verify optimality, add nonnegative multiples of the four losses to each of the 27 costs and subtract those same multiples of the allowed losses. The minimum over the resulting list is a lower bound for every feasible mixture. When a feasible mixture attains this bound the optimum is exact. The [verifier](../src/beacon_bound.py) checks this in integer and rational arithmetic. The two optima concern these specific orders and the observed mean requirements. They are neither lower bounds on all fixed readers nor statements about future data.

## Second comparison, matched work

Give the fixed methods the same **maximum mean reads** as the adaptive rule. Optimize only ordinary F1 by choosing a mixture again in every bootstrap sample. This alternative can have poor hard-case results.

- On SQuAD the winning fixed mixture combined depths one and two in the cheap order. It achieved 83.45 F1. The adaptive reader gained **0.478 [0.156, 0.768] point**.
- On AdversarialQA the best fixed choice was to read only two in predicted winner order. It achieved 25.81 F1. The adaptive difference was **−0.408 [−1.119, +0.129] point**. That fixed method lost 6.58 points on hard cases and 3.19 on late ones relative to exhaustive. The tests ask different questions.

The least expensive tested decision that passed the stronger requirements on both panels was the fixed-price summed winner rule, at 2.368 and 5.436 reads respectively. On the adversarial collection the less expensive 4.573-read split-price rule passed those checks but missed on SQuAD. The [protected balance model](RESERVE.md) passed both with 5.526 and 6.577 reads. No method passed the one-read requirement and all four quality screens.

[All 88 scores](../results/crossing_summary.csv) · [Group totals](../results/crossing_articles.csv.gz) · [Uncertainty](../results/crossing_intervals.csv) · [Best fixed F1](../results/crossing_envelope.csv) · [Paired method changes](../results/crossing_paired.csv) · [Decisions](../results/crossing_decision.csv)

## Where did the extra 2.30 reads go?

The following analysis was designed **after** the transfer results. On SQuAD, 307 questions (2.90%) did not have their source among the eight. On the adversarial collection it happened 676 times (22.53%). A source model that normalizes all probability across the eight candidates still expects a winner when the real source is absent.

| Position of the annotated paragraph | SQuAD questions | Reads | Adversarial questions | Reads |
|---|---:|---:|---:|---:|
| Absent | 307 | 5.90 | 676 | 6.81 |
| In the top three of both lists | 9,768 | 1.60 | 2,041 | 3.02 |
| Late in retrieval only | 342 | 4.20 | 109 | 6.16 |
| Late in the cheap order only | 55 | 5.51 | 49 | 6.14 |
| Late in both | 98 | 5.54 | 125 | 5.98 |

The change in the proportion of absent questions accounts for 0.742 of the 2.297 additional reads under the symmetric [two-group calculation](../results/crossing_shift.csv). A further 1.555 comes from more reading within the groups. Using all five rows, changes in proportions account for 0.955 reads and changes within the rows for 1.342. The largest within-group contribution, **1.141**, comes from questions with the right paragraph near the top of both lists. These are arithmetic decompositions. They cannot say how the policy would behave after changing the retrieval.

## Finding an answer and recognizing it

| Diagnostic | SQuAD | AdversarialQA |
|---|---:|---:|
| Correct paragraph retrieved | 10,263 | 2,324 |
| Paid for it | 9,895 | 2,150 |
| Returned its answer | 9,398 | 1,687 |
| Reads on questions where no correct paragraph was purchased | 2,738 | 5,234 |
| Reads after the correct paragraph had been purchased | 4,150 | 3,229 |
| Total paid reads | 19,745 | 12,494 |
| F1 of the paid reader given the correct paragraph, when retrieved | 90.74 | 39.20 |
| Best possible F1 from these nine answers, correct paragraph required | 90.44 | 34.20 |
| Best possible F1 without that requirement | 91.94 | 42.69 |

The last two rows allow perfect selection after observing the answer key. A zero-read choice selects the existing cheap default. Any nonempty subset returns one of the eight expensive answers. Each expensive answer is attainable by buying only its passage. Taking the best over nine answers therefore gives an exact per-question ceiling. Enforcing the source gives zero when it was absent. The ceilings use all questions. The earlier conditional F1 row excludes missing sources.

There were **4,601 reads on the 676 adversarial questions without the source**, 36.83% of all work there. Even if we could remove every one at no cost, the remaining 7,893 reads would average 2.63 per question. Another 3,229 followed a correct purchase. The reader cannot know these positions in advance. Even a perfect selector restricted to the current answers could not reach 43 F1 on this collection. The useful next targets are recognizing a failed retrieval, recognizing when the correct purchase has already been made and producing a better answer from that passage.

[Complete cost and answer sums](../results/crossing_breakdown.csv) · [Disjoint group construction](../src/crossing_cost.py) · [Independent score check](../experiments/crossing_grade.py)
