# Can an untested price or a better final answer reach one read?

[Observation that prompted the question](evidence/TILT.md) · [Earlier explanation of the additional search](TILT-DIAGNOSTIC.md) · [The design grid](TILT.md) · [Decision criteria](PROTOCOL.md)

## A finite, falsifiable question

The earlier grid failed to find a rule that spent at most one paid check on average and retained the four required mean scores. Even millions of grid entries can leave open some cheaper setting. Ask for the minimum possible average number of paid checks on the same 3,072 design questions, with each of the four mean losses at most 0.01 against the exhaustive reference. We allow a question-independent lottery over policies. A loss is averaged over the eligible questions for its metric. The optimizer knows this entire development set. The result is a statement about a finite sample with no uncertainty or transfer claim.

For a fixed setting, first choose one of the source and winner forecasts and one of the eight previous premium pairs. Hold the resulting order and all continuation scores fixed. Allow **every real nonnegative pair** of opening and continuation prices, including skipping all or forcing the initial purchase. The five nonconstant types of opening estimate in TILT are available. Choosing a price equal to the score declines that purchase. In addition offer the standard exhaustive answer at cost eight as an explicit control. All comparisons are relative to the prices resulting from the actual binary64 recordings. There is no assumption of exact continuous model arithmetic.

Compare four increasingly generous rules after buying a positive number of replies.

1. Return the best purchased answer using the original score and a retrieval-rank tie break.
2. Keep every purchased candidate that has no strictly higher-scoring purchased rival of at least its weight. An oracle that knows the reference grades may select the best eligible answer **separately for every question and stopping depth**. This includes all nondecreasing score bonuses on the rank weight with ideal real comparisons. It can be more powerful than any one common bonus.
3. Allow the same oracle to return any purchased full reply.
4. Also give it the original free locator answer after purchases.

At zero purchases all four return the locator. The clocks, order, rates and first decision have access only to their usual observations. The oracles influence only the final choice and are intentionally unavailable controls. If a lower bound exceeds one for an oracle, a fully implementable member of its class cannot meet this particular target on the design sample. A feasible oracle mixture below one shows only the limits of the argument.

## How to verify

Use a sweep over all distinct decision ranks with an independent check against small explicit cases. Find a feasible mixture and nonnegative prices on the four quality requirements. Check the proposed minimum using integer arithmetic, even if a numerical solver suggested the choices. Report any nonzero gap. Show the number of grid pairs represented, including duplicate purchase patterns. Keep the public inputs numerical, with independent ordering inside each family, relative score differences and anonymous threshold ranks. Keep text, model features, question identifiers, request order, probabilities, exact passage coordinates and model states outside the proof. A successful verification checks the supplied table. Reconstructing that table from observations is a separate step.
