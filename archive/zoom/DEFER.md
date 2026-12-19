# Can we afford a prediction for every unread passage?

[Why exact observation order stalls](evidence/VETO.md) · [Earlier timing](evidence/GUTEN-LIVE.md) · [Definitions](GUTEN-INSPECTION.md)

Our earlier three-read method spent 41 seconds calculating cheap predictions. Most of the work was in expanding possible phrase boundaries for 29 unread regions per request. A region can lose before we expand even one of its phrases. Test whether a limited neural reader can use all of the cheaper estimates while paying to expand only those that could win.

## Scientific claim

Fix the 32 candidate regions from the earlier study and their initial pre-read scores. Rank them once by descending initial score, breaking ties by original index. A policy buys a prefix of that ranking. For observed locations use the same neural response and upper allowance of two log units. For the other locations use their initial mass and punctuation-based phrase forecast. This **changes** the full model being approximated. Test whether it preserves complete evidence, separately from the mathematical agreement of two implementations.

For any fixed purchased set and replies, compute exactly the same three addresses and integer scores as using every corresponding phrase distribution. Delay expanding regions as long as possible. Each expansion must be either for an observed location or because at least one optimistic winning plan uses the region. Run a second check against a full calculation. Count both kinds of request. Test the separation of payments and later observations, tie order, overlapping candidates, empty supports, single queries, grouped execution and pathological cases. Do not charge a model response that was never requested in live service. Do charge the preparation of all ranking features, including question vectors.

## Choices before evaluating the new displays

Use the original 24 development training books and 16 validation books. Retain the fitted model and the previously fixed allowance. These 60 test books have been used in prior analyses. This study is diagnostic. A validation selection does not turn them into a new test set.

Use fixed counts from zero through 32 for the numerical comparisons. For variable counts use the same initial ranking. Buy at least one or two observations and at most 4, 8 or 16. Consider a score gap from 0 to 4 in quarter units. The following three policies differ in when a new response can change the next purchase.

1. Choose in one round. Keep candidates within the gap of the initial best score.
2. After the minimum batch, choose one final batch. Keep the remaining candidates within the gap of the highest observed score, each score capped by its prior plus two.
3. Reconsider after each purchase following the minimum batch. Stop at the first next score strictly below the current best capped observation minus the gap.

An equal score is included. Each candidate is purchased at most once. Ranking, scores and batch boundaries may depend only on public inputs and the paid replies so far. The public view of the input is allowed to see the entire question. Comparisons among independently timed readers use identical access to any shared acceleration.

Select each family's primary rule by the lowest total validation **input tokens** among those losing at most half a point on average over the three widths compared with the exhaustive bounded model. Break ties by higher evidence count, fewer calls to the decision policy summed over requests, then lower minimum, maximum and gap. If a family has no passing choice prefer highest evidence and then apply the same order. Publish every validation choice. Keep the family winning the same comparison across these three as primary, breaking a final tie by earlier family. The quality floor of one point on 60 books remains unchanged. Save the choices before computing the new test decisions. Report each selected policy. Do not use any hindsight selector as a deployable method.

## What counts as a gain

For 1,800 questions on 60 books require **at least 2,682 complete matches in 5,400 views**. Score all views with exact case-insensitive source matching as before. Require all previous words to survive expansion. Compare bill and accuracy against the 1,609,839-token adaptive bounded reader and all fixed counts. Use separate challenges of at most half that reader's input and half the cheapest other qualifying fixed input. Show both sample results and 95% resampling intervals for differences and ratios, using 10,000 paired book resamples with seed 201229. Recompute the qualifying fixed choices in each resample relative to that resample's full quality. Report empty sets explicitly. The competing fixed controls use the same delayed evaluation.

For live comparisons test the prior, method-specific fixed choices, new policies, the earlier adaptive rule and the fastest prior qualifying fixed method. Record warm elapsed time in independent model runs. Charge actual service through delivery of the original excerpts. Keep cold preparation separate. Fix this timing panel and its details in a further protocol before running it. Require a factor of two against the fastest qualifying competing fixed service. No count reduction can substitute for this time test.
