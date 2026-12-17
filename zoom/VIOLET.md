# Can we plan verification with the reader's own forecast?

[Baseline and lower bound](evidence/ASTER.md) · [Prior forecast](evidence/AZALEA.md)

This follow-up is motivated by the failure of unweighted lookahead to improve on longest first. In the primary comparison the best direct order spent 7,591 ideal checks while the sum of the retrospective minima over these same probes is 4,991. No scheme confined to that alphabet can halve its count. The aim here is to close a **measurable fraction** of the remaining gap and to understand whether the word cost moves in the same direction. Do not equate any ideal bit saving with an inference breakthrough.

## Scope and input

Keep the three ordered signed differences of the two readers. Start with no probes. Use all 60 books, all 1,800 requests and all five original comparisons. Primary is the comparison with the three direct leaders. Use only a forecast already available for the committed policy. Treat the signed positions and conditional probabilities of the nonnegative AZALEA mixture as a distribution over individual possible occurrences. Merge predicted locations giving the same bit vector on the displays. The oracle can still have multiple matches or none. It is the only access to actual marks. The forecast affects ordering alone. Even if every prediction is wrong, all three returned differences must be exact for every possible world consistent with the bit transcript.

## Decision and controls

Price a query first as one call, then as its length in words, then as one call plus one 64th of its length. Track both original counts in every run. Compare against all earlier direct orders with early stopping, decreasing prior hit probability, increasing probability and decreasing probability per word. Give those direct rules normal containment propagation and the same stopping test. Add a direct rule choosing the best of these static orders by its predicted total cost. Report this choice and its charge.

For each eligible first query, estimate the expected price of following a fixed continuation under the conditional forecast, separately on each possible reply. Include as continuations all the direct orders just specified. Replan on receipt of the actual bit. No zero-probability branch can be pruned from the *correctness* check. When the observed replies eliminate the whole forecast, return to a predetermined direct order, longest for call cost, first appearance for words, longest for the blend. The theorem concerns improvement of **predicted** total cost. Test realized costs independently. Include the frequency of exhausting the forecast, predictions and disagreement, measured computation time excluding the common upstream model and clairvoyant calculation, and the separate contribution of reading words. Report timing under concurrent load for diagnosis only.

Recheck small problems with exhaustive possible worlds. Compare on books to the strongest direct order, reselecting it at every draw, with 10,000 paired whole-book draws and separate summaries per cost definition. Show change relative to ASTER and the unrestricted retrospective minimum. If the learned distribution misallocates real work, identify the failure mode. All results are exploratory.
