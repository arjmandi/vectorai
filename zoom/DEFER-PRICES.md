# Can the adaptive rule beat a random mix of fixed readers?

[Original threshold and selection](DEFER.md) · [Earlier fixed comparisons](evidence/DEFER.md) · [A linear program for fixed mixtures](src/guten_price.py)

This is a secondary analysis on the same books. We have seen how the original controls and three primary choices performed. Keep their results. The hypothesis here is that the information from the first paid response is worth more than random variation in the number of passages read.

## Selection

Use the original 339 validation results and no new fitting. Widen the **validation** tolerance to match the one-percentage-point **evaluation** tolerance, keeping all other choices and ties unchanged. On the 480 validation questions the target is therefore 693 of 1,440 complete phrases, compared with 707 for the full model. The least expensive choices are one round with a 2.25 gap and a maximum of four, two rounds with a 0.25 gap and a maximum of eight, and after each read with a 1.50 gap and a maximum of four. All have a minimum of one. The two-round rule wins at 137,169 input tokens and 697 matches. We have verified these validation counts. Freeze that primary and these two controls before evaluating their new test combinations. Retain the three earlier adaptive choices in the table for context. Do not select for good test outcomes.

## Strong comparisons

Use the same 1,800 questions and the current reference of 2,736 hits, so the floor is 2,682. The fixed pool includes 65 policies. All use the forecast of §809, choosing zero or exactly 1 through 32 observations either in the original retrieval order or in the learned prior order. Use the independent measurements for those policies. Allow any mix of these fixed readers with the same probabilities for every question, including probabilities chosen with full knowledge of aggregate test quality. The mix cannot be chosen per question or book. Credits and costs below are expectations over that randomization.

1. Find the cheapest eligible individual control and the cheapest eligible random mix. Require the candidate to reach the quality floor and spend no more than half of each cost.
2. At the candidate's actual input cost, find the highest expected evidence recovery of any random mix. A positive gap means the question-dependent choice beat all of these mixtures at equal input.
3. At the candidate's actual evidence recovery, find the cheapest random mix. State which two fixed alternatives and probabilities achieve each optimum. An unattainable quality for fixed methods is a distinct outcome. Never give it an arbitrary numeric speedup.
4. Check whether using only the best fixed choice for each request with the answer key could still improve the outcome. This last result is an upper bound on the opportunity and does not qualify as a reader. Determine the minimum cost of improving upon the no-observation baseline at the original floor with the actual saved outcomes. Show the extreme case of cost-free access to any of the fixed predictions separately.

Use 10,000 paired book resamples with seed 201232 for the first three comparisons. Recompute the eligibility floor and the entire mixture for every draw. Count invalid or unbounded estimates explicitly. Give descriptive two-sided 95% intervals. Independently verify the single-sample mixture results with linear programming. A timing gain would need a separate measurement. The live test already running uses only the original choices.
