# Can we prove the words are right before we know the score?

[Question](../VETO.md) · [Five proofs](../THEORY.md#803-optimism-when-the-possible-phrase-boundaries-are-public) · [Reproduce](../REPRODUCE.md#iz-prove-the-display-without-buying-its-score) · [All results](../results/veto_summary.csv) · [Minimum costs](../results/veto_limits.csv)

**Sometimes.** On question 28 of book 93 the original reader requested candidates 0, 11 and 23 for 510 input tokens. Reading only candidate 0 cost 138. Whatever the other candidates might report within their allowed bounds, the three excerpts had to start at words **20,830, 20,797 and 20,685**. All three contained the complete reference phrase. Unseen replies raised the total predicted credit from 96,080,835,406 to 96,089,744,739. Those extra digits were irrelevant to this reader. The exact minimum cost of certifying the positions was 138. Certifying their scores cost at least 510.

Over the [same 60 books](GUTEN-INSPECTION.md) this opportunity was too small. The display rule saved **3.59%** of the adaptive reader's joint input. Even a selector that had already seen every reply could save at most **4.53%** while certifying identical displays under this uncertainty model. We wanted 50%.

## What the proof buys

A question has 32 candidate regions and must return three nested excerpts of 48, 112 and 224 words. An observation buys a list of likely phrases and their model weights. A missing reply can place up to its public cap of predicted credit on any combination of admissible phrases in that region. Punctuation gives us a finite list before the question. We do not give the selector the eventual top 32 phrases, or their weights, in advance.

Take the best display on the observations so far. Ask whether **any** permitted completion could make some competitor win. Credit that benefits both plans cancels. The worst possible gain for a competitor is obtained by spending each missing region's entire cap on the single phrase most favorable to that competitor, or spending nothing. We search every competing placement simultaneously using the change points of the summed field. A tie favors the earliest placement, first at the largest width. A passing test is necessary and sufficient for agreement on positions. A failing test identifies a possible rival and a region that could support it.

For each of 1,800 questions the starting rule is the earlier bounded reader with allowance two. It has **2,736** successful views. The [uncapped quality study](GUTEN.md) has **2,758**. We compare equal underlying forecasts here. Prefix tests keep the original sequence of reads and only change when to stop. New orders also change which observation is requested.

| Requirement | Reads | Joint input | Fewer tokens | Requests with incomplete score at return | Decision time |
|---|---:|---:|---:|---:|---:|
| Original midpoint rule | 10,312 | 1,609,839 | — | 0 | 0.86 s |
| Possible phrases, exact score, original order | 10,191 | 1,591,717 | 1.13% | 0 | 1.88 s |
| Same order, positions alone | 9,998 | 1,562,027 | 2.97% | 149 | 3.43 s |
| Choose again, exact score | 10,159 | 1,586,839 | 1.43% | 0 | 1.20 s |
| Choose again, positions alone | 9,935 | 1,552,032 | 3.59% | 187 | 2.86 s |

All five returned the same 5,400 excerpts. Incomplete score means the contribution actually observed was smaller than the completed value. The positions rule spent less on 338 questions, more on six and the same on the rest. The paired 95% interval for input saved was **3.14% to 4.06%**. The typical request still needed four inspections, the 95th percentile needed 13 and the hardest needed 31.

The timings above charge selection and verification of requested observations within the decision procedure, with stored replies. The additional 2.00 seconds of decisions may consume the apparent savings. These timings omit computing the neural replies, building the shared list and the separate retrospective checks. The trial ran alongside another model job. Use the [independent live run](GUTEN-LIVE.md) for the actual time of the original rule. None of these input ratios establishes a live acceleration.

## What happens if a nearby solution is enough?

We kept the same reader and required a specified fraction of the highest **total predicted credit** over all three widths for every allowed completion. This permits words to move. The following table measures both the change of position and the actual containment of an independent reference phrase.

| Required credit | Input | Requests moved | 48 | 112 | 224 | Added / lost views | Change in containment, points with 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact positions | 1,552,032 | 0 | 669 | 947 | 1,120 | 0 / 0 | 0 |
| 99% | 1,461,752 | 141 | 669 | 947 | 1,119 | 0 / 1 | −0.02 [−0.06, 0.00] |
| 95% | 1,336,956 | 361 | 669 | 947 | 1,116 | 3 / 7 | −0.07 [−0.19, +0.02] |
| 90% | 1,245,903 | 509 | 668 | 949 | 1,112 | 7 / 14 | −0.13 [−0.35, +0.06] |
| 80% | 1,119,453 | 713 | 667 | 942 | 1,093 | 9 / 43 | −0.63 [−0.98, −0.31] |
| Two thirds | 990,333 | 862 | 666 | 940 | 1,085 | 19 / 64 | −0.83 [−1.20, −0.48] |
| Half | 838,174 | 1,016 | 661 | 933 | 1,062 | 33 / 113 | −1.48 [−2.00, −1.00] |

The goal required **at most 804,919 input tokens and at least 2,682 complete phrases**. The two-thirds rule kept 2,691 and saved 38.48% of input. Its interval still includes a loss larger than one point. The half-credit rule used 52.07% of the original input and recovered only 2,656. Neither passed both tests. The intervals use 10,000 paired resamples of the 60 books, seed 201227. They describe this diagnostic, with no adjustment for multiple alternatives.

**The only loss at 99%.** For question 30 of book 96 the first two views stayed at 10,694 and 10,630. The last moved from 10,623 to 10,518. The reader saved 127 input tokens, kept 56,481,491,117 out of 56,481,637,833 credit units and lost the sole complete match. Preserving 99.9997% of the realized predicted value still permitted a 105-word shift. There is no general continuity from the scalar model score to the meaning of the displayed words.

## How much more could any selector save?

We allowed a separate search to see all responses. An observation is compulsory if removing it alone from the complete evidence permits a successful challenge. Starting with that set, find the worst rival. Every successful extension must reveal at least one observation that reduces that rival's advantage. Branch on every such observation. The search stops exploring a branch when it cannot improve an already successful bill. We checked these minima against small exhaustive instances and repeated the full computation.

| Required output | Compulsory input | Greedy deletion | Exact minimum | Requests already optimal |
|---|---:|---:|---:|---:|
| Positions and score | 1,495,908 | 1,581,391 | 1,577,190 | 1,600 |
| Positions alone | 1,453,324 | 1,541,384 | 1,536,965 | 1,566 |
| Same two-thirds display | 833,677 | 955,593 | 949,373 | 1,360 |
| Same half-credit display | 660,113 | 795,222 | 788,255 | 1,335 |

The last row meets the work target with hindsight, while returning the same insufficient evidence. For approximate outputs the bound fixes the particular display already returned. A different display might be cheaper to certify. The result also leaves open a better-trained scoring rule, useful predictions for unread regions, improved retrieval or uncertainty sets exploiting correlations among replies. The present proof treats replies as independently variable up to the cap. A model that secretly knows every response is outside that information constraint.

## How to check it

[Times](../results/veto_clock.csv) · [Book pairs](../results/veto_books.csv) · [Stops](../results/veto_stops.csv) · [Orders and views](../VETO-VIEWS.sha256) · [Independent marks](../VETO-GRADES.sha256) · [Hindsight sets](../VETO-BOUND.sha256)

This is a follow-up on previously scored books. The new views were sealed before applying the existing reference marks. All 19,800 request traces and all 14,400 hindsight minima replayed. The positions rule needed 43,515 field integrations versus 12,112 for the original. It considered at most 24 class combinations in any decision. Worst-case work can still grow exponentially with overlapping unresolved regions.

The [public representation](../VETO-PACK.sha256) stores 40 bytes of boundary bits per distinct core plus a shared index before compression. In 897,720 bytes it reconstructs the original 20,297,551-byte array archive of 11,144,264 admissible pairs for 34,924 distinct cores, byte for byte. [Why the code works](../THEORY.md#808-reconstructing-the-possible-phrases-from-their-boundaries) relies on punctuation in one passage. This is a compact encoding of possible locations alone. It supplies neither the phrases' content nor their probabilities.
