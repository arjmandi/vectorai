# Can we cut the number of generated replies in half and preserve the vote?

[Target](../VERBENA.md) · [Orders](../VERBENA-ORDER.md) · [First bound](../VERBENA-LIMIT.md) · [Tighter bound](../VERBENA-COVER.md) · [Grading](../VERBENA-GRADE.md) · [Proofs](../THEORY.md#947-when-can-an-unread-response-still-change-a-nested-vote)

**No, under this guarantee on these 1,800 questions.** The best tested fixed order with the same exact stopping test used 84,414 calls. To halve it would require at most 42,207. Even with perfect choice of what to measure, an exact certificate in our uncertainty set needs **at least 50,580**. The resulting ceiling on the ratio is 1.67×. The best observed adaptive order reached 1.08×. A method that tolerates uncertainty, exploits stronger constraints on the decoder or chooses its target by answer quality can escape this bound.

## What must remain unchanged?

Give each of the 220 earlier evidence policies one vote at each width. A response scores its average token overlap with the votes at its width. Choose three compatible displays with the greatest summed score, keeping the original source locations, replies and tie order. Only the first 16 normalized tokens are used in each internal vote. Return and grade the **whole** answer. The same prompt within the same question is charged once. Do not query extra empty controls for this task. The [full archive](POPPY.md) has 112,612 purchases including those controls. Here the denominator is all **110,861 distinct candidate prompts**, with no deleted questions.

The stop decision must withstand every possible completion of the unknown votes in the stated class. We allow any set of up to 16 atoms, using occurrence slots for repeats. We permit independently varying unknown replies even when the real model would couple them. This is conservative for an actual reader. A purchase always reveals all identical inputs together. The winner's three replies must already be paid for and visible. The question's prior locations and the number of input tokens are visible, but no unread reply or output length is exposed.

## What makes the proof stronger?

For a fixed challenger, an unknown vote can favor it only by as much as its advantage over the incumbent. Its contribution to both sides uses the same answer. Accounting for that coupling gives the exact maximum margin, even for an unpaid challenger that can choose its own atoms. Combine the bounds over compatible paths, resolving ties exactly. [Exhaustive enumeration](../results/verbena_paths.csv) covered 1,695,744 small histories and 48,706,686 completions, with 94,410 more early certificates than the simple worst-unit bound. We also [tested the atom arithmetic](../results/verbena_bounds.csv) independently.

Then give the analyst the key to every actual response and ask how few observations could ever certify that winner. The individual threats give a necessary number of purchases. That [first calculation](../results/verbena_test_limits.csv) required only 40,939, leaving room below the twofold threshold. Different threats, however, may need **different purchases**. The [joint calculation](../results/verbena_test_cover.csv) requires a single set covering all necessary reductions. A bounded search rules out cheap branches only using proven inequalities. Unfinished branches cannot strengthen the bound merely by timing out. Shared purchases are charged once and omitted constraints can only reduce the floor. See [the price argument](../THEORY.md#948-a-price-floor-for-the-same-winning-vote) and [the covering argument](../THEORY.md#949-separate-a-competitor-then-require-the-same-purchases-to-cover-all-competitors).

| Measurement or requirement | Calls | Unpadded input tokens |
|---|---:|---:|
| Read every candidate | 110,861 | 28,939,440 |
| Fixed mass order, loose unit bound | 110,219 | 28,726,099 |
| Best tested fixed order with exact check | 84,414 | 21,430,697 |
| Primary adaptive, prioritize the contender | 89,072 | 23,970,121 |
| Alternative adaptive, prioritize involved levels | 78,382 | 20,037,851 |
| First necessary price | 40,939 | 10,375,471 |
| Joint necessary price | **50,580** | **12,449,864** |

The two prices are separate objectives. A single schedule need not attain both floors. Under equal weighting of displays, the fixed call price was 103,095, the primary adaptive cost 100,080 and the joint floor 84,392. Comparing only to exhaustive reading would conceal the cheaper fixed strategy. These results concern guarantees of the returned **choice**, which need not certify the numerical winning score.

## What was observed?

The [paired comparisons](../results/verbena_differences.csv) retain all 60 books and reselect the best fixed order per price in 10,000 draws. Positive savings mean fewer calls per request. With the primary weighting the contender priority **cost** 2.59 more calls [1.88, 3.31]. The alternative saved 3.35 calls [3.10, 3.62]. It saved 3.54 [3.15, 3.94] on the 854 questions with at least 60 inputs and 3.13 [2.47, 3.81] on the 328 for which no single display collected one third at any scale. Ratios were only 1.06× and 1.04× on these groups.

The [quality table](../results/verbena_quality.csv) shows 15.43, 15.60 and 15.09 answer F1, with 692, 1,024 and 1,191 complete supporting phrases. There were 4, 3 and 3 exact answers and 608 questions with at least one F1 decline. The [mean gain](../results/verbena_answers.csv) was +0.29 [0.04, 0.53] versus the earlier MAGNOLIA choice, −0.06 [−0.40, −0.03] versus the strongest of 220 earlier settings and −5.17 [−5.74, −4.68] against equally informed direct alternatives. A correct certificate can preserve an incorrect answer.

Internal clipping affected 4,608 prompts. Removing the cap changed 24 path choices with the primary weights and 42 with equal display weights. Mean primary F1 changed by less than 0.001 points. The [uncut calculations](../results/verbena_ties.csv) matched the earlier implementations in all four comparisons. Executing the [order simulations](../results/verbena_test_files.csv) took 29.20 and 19.13 seconds respectively for the two sets of orders under load. This excludes real answer generation, evidence localization and the service path. It establishes no time advantage. [A different objective](../CRESS.md) asks what an observation tells us about answer quality.
