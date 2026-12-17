# When an early decision has already seen the end

[Original study](evidence/GLIMPSE.md) · [Earlier selection](GLIMPSE-FIT.md) · [Interpretation](THEORY.md#770-reading-the-order-of-hints-through-a-differential-equation)

The reader stopped voluntarily on 559 requests, but its schedule also routed 290 complete descriptions through a predictor intended for prefixes. Of 25 losses, 21 happened in the latter group. This was the planned behavior and a design mistake. It was visible in the validation set too. The panels and the earlier comparison are known. Any improvement here is a follow-up on exactly these descriptions. We should test the principle on new requests before generalizing.

## Change a single decision first

Use the full model **whenever** an end signal appears. This costs no extra words. Do not mix the full and partial models based on whether they are right. On every voluntary exit use the same earlier predictor. The earlier threshold on the order reader is three starting at 96 words. Check that every consumption decision is unchanged in this repair, every voluntary outcome is identical and the losses and gains on terminal descriptions go away. Measure the effect on all eight readers. Include all the earlier direct and fitted scores without further training.

## Can stopping earlier work too?

Allow a gap threshold independently at each of 24, 48, 96 and 192 words and keep the previous full predictor after that. At each stage try 0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8 and never. A terminal input always takes precedence and receives the full predictor, with only the received words. With nonterminal input and a sufficiently large gap, return the prefix decision. The table of gap thresholds is the only object that will be tuned. Consider all 20,736 settings for each approach. Try a single common threshold and earliest eligible stage from the same menu as a separate control. Select with validation **only**, using the earlier unaltered weights.

The original half-input and 2× service goals leave little room to stop at a later point in the distribution of test lengths or to pay for several computations. Reserve 10 percentage points for this by targeting **40%** of validation words. Among schedules with at most 40%, require a loss of at most 0.25 points relative to reading every description with the same method. Also require an estimated lower limit of at least −1 point by the paired title normal approximation (equal titles, sample standard deviation times 1.96 divided by square root of the number of books). Prefer the least word cost satisfying both, then the greater lower limit, then the higher accuracy, then fewer confidence checks. Break any remaining ties with earlier grid order. If none qualify, choose by those two quality conditions alone without the 40% restriction. Never stopping is always eligible under the latter rule. The normal approximation is a choice heuristic. Keep the final 10,000 paired title resamples with the original seed and the original goals on both observed and lower limits.

Use the order model and independent thresholds as the primary adaptive method on test. Compare with
1. the full model chosen on the earlier validation set,
2. the original adaptive rule and its terminal-only repair,
3. the best fixed mixtures using all of the earlier models on this test at the actual word cost, also giving those policies the appropriate full predictor when they have already reached the end,
4. every method with the same privilege of changing its stopping policy and
5. an adaptive policy applying the same threshold whenever eligible.

Compare the early stopping mixture to the best fixed mixture again in paired resamples of the books, recalculating the mixture at the achieved budget within each resample. Weight word budgets as total word counts under each resample. A fixed rule taking the first 24 words always fits. Report the observed and lower limit of the accuracy difference. Full model performance is a second test with its own criterion. Include counts of every gain or loss. An incorrect prefix now has to involve an actual early stop.

## A fair test of time

Clock the service by actual call from a new description to a chapter. Apply any tokenizer or serving acceleration to the full and simple readers too. Use one numerical thread, identical tokenization and sitting state of the book, warm up once and shuffle methods over seven rounds. Check address, word charge and posting count against the frozen choices and report the gap errors separately. Require no changes. The primary ratio is full order time divided by time for adaptive order, with the same backend. A claim of reaching the three operating limits requires at most half the words, at least −0.5 points and a paired lower limit of at least −1 point against the full reader, no decision changes in serving and at least 2× on measured time. Show the previous word index time as well. If the service falls short, report where the time went. No choice in this study changes the earlier failure.
