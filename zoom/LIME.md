# Can we prove the best quotation with just its overlaps?

[Previous proof using lengths](evidence/OLIVE.md) · [Realistic cost of that proof](evidence/PLUM.md)

A decision already has a proposed quotation. The earlier theorem used just its probability and the lengths of its rivals. Suppose we can also tell how much of a possible reference overlaps this proposal. Can we certify the choice without naming the other words or listing other possible returns?

## Information available

All bags and occurrence counts are as in the earlier word overlap problem. Let $A$ be the nonempty proposed bag of length $a$ and $R$ be the hidden reference. Empty references contribute zero for every possible return. Use a known cap $K$ on the length of any return and reference. We want the best expected word F1 over all bags with repetitions. The menu may be restricted to actual phrases when using a sufficient condition.

1. For every possible length $r$, record the expected number of words shared by $A$ and $R$ times the probability of that length, as well as the length probability.
2. Instead of one mean, record the joint distribution of the length and the count shared.
3. In addition, keep the marginal probability by length of each individual occurrence belonging to the proposal.
4. Finally use the marginal probability by length of every possible occurrence.

The first two cases intentionally use **only** the named statistics. For example, the first one need not even contain the proposal mass. For all four cases, find a sharp test of whether the information forces the proposed answer to be optimal. Give a separate condition for a unique winning bag. For statistics that forget other words, show a simultaneous completion attaining the bound with a single fresh word. Account for the constraint that the second occurrence of a word requires the first. Characterize which comparisons can waste work, and which might reverse an earlier answer.

## Controls

Use independent exact enumeration with repeated words, point masses and mixtures. Check the claimed sufficiency against every permissible competitor and check sharpness by explicitly completing the observed statistics, including degenerate ties and a proposal that is not the most likely answer. Check the smallest examples on an unrestricted vocabulary and test larger synthetic distributions through length 30. For the fourth test compare with the best expected utility, which can be attained by a return with zero reference probability. Include cases with empty outcomes. Test that more available information can only lower the worst competing score when the observations are derived from the same law.

Keep any resulting timing study separate and count the work of gathering these statistics as well as deciding what they imply. The question here is whether the information suffices, even if an optimal computation for it remains expensive.
