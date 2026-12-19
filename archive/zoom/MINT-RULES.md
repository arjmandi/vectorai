# Freeze the last-choice rules

[Design](MINT.md) · [Charged replies](evidence/LYCHEE.md) · [Opportunity](evidence/FIG.md)

The two complete queues and two paid readers gave 65,536 answer records. All supplied maxima were legal and their scores were maximal on recomputation. None became empty after normalization. Independent checks of 272 endpoint laws differed in probability and expected overlap by at most $3.89\times 10^{-16}$. No new disagreement choices have been graded.

## A single question

Retain exactly the original LYCHEE paths and orders of `main_48`, `step`, `direct` and `original`. Use the same policies at 52, 55 and 64 calls per 64 requests for sensitivity. On the first purchase and all subsequent purchases keep the previous candidate request, conditional offers, prices and tie order. Only the returned reply can change. If no purchase occurs, return the original proposal. After a purchase the candidates are that compact reply and the most likely legal interval from each paid reply. The possible terminal actions intentionally exclude newly computed intervals.

Let $p$ be the original normalized blend prior, $s$ the compact reply's address. For a paid entry, use its conditional probability $q$ from GATHER, RESCUE or their 0.75/0.25 geometric odds blend. Interpolate the relative source mass in log coordinates from $\log p$ to $\log(1-p)+\operatorname{logit}(q)$ at time $t=1/4,1/2,1$. Use $t=0$ once as a prior control. Leave unpurchased sources unchanged. Each mass is multiplied by the corresponding difficulty premium for $(u,v)$ in $(0,0),(2,2),(2,8),(2,32)$. Normalization by a common positive sum has no effect on a comparison.

If an address was purchased, use its observed answer as a local prediction. If the compact answer's location is still unpurchased, that answer supplies the prediction there. Other unpaid locations contribute no word predictions. Attach within-source credit in five ways.

1. Unit credit at each observed address.
2. Peak interval probability at temperature 1 for paid, original lower estimated positional overlap for compact.
3. Expected positional F1 at temperature 1 for paid, same compact reliability.
4. As in 3, but when the original location was purchased, split its predicted text mass equally between its two proposed texts, preserving each reliability.
5. The same split as 4 with paid temperature 2.

For each eligible output, sum these local predictions times normalized word F1 against its text. For an address-only alternative, retain only the local predictions at that same address. Add a location credit of 0, 0.5 or 2 times the address's full premium-adjusted source mass, even for two candidates at the same address. Multiply the incumbent's final score by 1 or 1.1. Break ties in favor of the incumbent, then by lower purchased address with the compact answer last. A compact answer already purchased at its location remains an available action.

## Comparisons

The primary uses `main_48`, the blended posterior at time 1, $(2,8)$, expected overlap at temperature 1 without a split, cross-address word agreement, 0.5 location credit and no incumbent bonus. Keep controls substituting the three other acquisition policies and the individual alternatives to each setting, including the prior, both unblended posteriors and intermediate times. Retain the previous terminal rule. For each of the four acquisition policies select one alternative overall and one each with and without cross-location agreement on the first queue, by smallest maximum one-point floor violation (zero for a pass), then by F1, then enumeration order. Select an overall winner as well. Keep the primary and overall choice at the three additional allowances. No reselection on the second queue.

Compare the earlier 54,516 fixed options plus **all 2,400 combinations** of these return rules for each of the four within-question paths at each of eight forced depths. Different rules may repeat the same choices. Track the number of unique choices and reprice the best fixed mixtures at strict and tolerant floors. Reselect at the actual bill inside each draw. Include the exact random reassignment of depths in expectation, shuffling opening priority, hard groups and the control keeping the earlier terminal choice. These remain exploratory adjudication and counted-work tests, regardless of the resulting advantage.
