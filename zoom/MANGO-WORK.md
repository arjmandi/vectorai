# Decide what to buy before any full answer is available

[Method](MANGO.md) · [Cheap alternatives](MANGO-RISK.md) · [Earlier held checks](evidence/PEAR.md)

This is an allocation test. The complete compact forecast on all eight candidates is available to every rule, with an explicit charge in any subsequent service. We use both compact networks even when one rule ignores a forecast, making the read-count comparison favorable to neither. A production service can omit operations that a rule never needs. No service speed is inferred from this replay.

## Price and allocation

Define a distribution on the eight sources. For the primary use the arithmetic mean of three softmax distributions with respective logits $P+2H$, $S$, and $0.5P+S$, using the retrieval log score $P$, locator value $H$ and compact source logit $S$. Also test each, retrieval alone and $0.5P+0.5H+0.75S$. Use the same ranking if forced to read fixed depths. Preserve deterministic tie order. The zero-read response uses the top source. Score the cheap answer at this source by the following estimates.

- For MAPLE, SUMAC and normalized geometric maximum-probability spans use their maximum conditional probabilities. For maximum-overlap counterparts use their respective expected positional F1.
- For the two-reader average action use its average utility. For the robust and least-regret actions and the unchanged locator use the minimum utility across the two forecasts.

If the resulting confidence is $u$, the predicted value before a full read is $p_1 u^a$ for ranked passage probabilities $p$. Use $a=1$ and $a=3$. The model value after $k$ reads is the total probability of the first $k$ passages. This is a deliberately ideal prediction of the benefit of reading them. Only **actual** purchased reader responses are scored. A purchase replaces the cheap reply with the winning paid span, maximizing the earlier retrieval plus 1.5 times the earlier paid signal within the acquired prefix. There is no post-hoc access to a rejected full passage. The ordering and the number of reads are functions of the initial predictions alone.

Allocate mean purchases of 1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 1, 5/4, 3/2, 2 and 3. Use the concave majorant of each predicted curve. Sort the unit slopes across the queue and truncate at the budget, giving stable precedence to earlier units. Bound any rounding error in the surrogate. Keep every prefix separately for verification. The principal comparison is the robust span with the converged reader, averaged sources, exponent one, half a purchase per question and the original full reader. Also run both original and adapted full readers for all settings. For each of the three compact models, select one tune policy by smallest worst positive shortfall across the four one-point floors, then fewest reads, largest answer F1 and earliest enumeration. Include an independent choice for the full cheap family regardless of model. Keep the primary if it loses. All follow-ups on these queues are exploratory.

## Fixed and shuffled controls

Offer fixed depths zero through eight, all six source rules, all cheap actions and compact models, and every original, adapted, heat, attention, continuous and uniform reader width at every positive depth. Use the strongest depth-wise answer F1, and the upper envelope of query-independent mixtures at the actual mean purchase count. At each floor also solve for the cheapest query-independent mixture jointly satisfying answer F1, source accuracy and both hard-case F1 requirements. A failed mixture is still reported. Verify the original full eight-read records against PEAR. The earlier strongly adaptive controls will be shown separately.

Use the same 2,048 questions on each queue. Recompute the fixed leaders and mixtures in 10,000 paired article draws for answer gains. Recompute the adaptive mean bill in each draw. Include the same allocation randomly reassigned to questions, without changing their own ordering of passages. Report actual purchased token-layers and attention counts, the number of cheap forecasts and all hard groups. Require an advantage over the best fixed mixture **and** twofold fewer reads at the floor. Neither substituting a small fraction of a call for a shortened read nor using the eight-read reference as the cheapest comparison is allowed.
