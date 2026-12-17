# Can a single contextual pass preserve complete quotations?

[Procedure](../POOL-VIEWS.md) · [Reader construction](POOL.md) · [Validation](../results/pool_validation.csv) · [All test counts](../results/pool_summary.csv) · [Changes](../results/pool_changes.csv) · [Prices](../results/pool_prices.csv) · [Mixtures](../results/pool_mixtures.csv)

**One pass worked at the sample threshold. Its adaptive advantage fell sharply against the expanded comparison.** On 60 books the selected reader used 679,227 joint input tokens to recover 2,717 full quotations across 5,400 excerpts. It cleared the original floor by 35 and the stricter floor by 18. The uncertainty interval permits a loss greater than one percentage point. An optimized random mixture of fixed counts could reach the original floor with only 4.8% more input in expectation.

## The chosen rule

Among 2,034 validation choices, the least expensive passing reader used Bekko on the whole passage, integrating smaller regions from the same token states. It reads the first ranked region. If the next initial score falls more than 1.50 below the strongest updated score, it stops. Otherwise it reads one more and checks again, to a maximum of eight. Each paid response can raise that region's score by at most two. The other regions keep their forecasts. The solver selects nested excerpts of 48, 112 and 224 words. The public [decision](../output/pool-choice.json) was fixed before computing test views. The best unrestricted validation choice was the same.

On the 16 validation books, this reader used 1,152 observations and 179,431 joint input tokens. Seven fixed observations per question used 3,360 and 528,149 respectively. Both achieved the target of 700 hits across 1,440 excerpts. A fixed five already had 698. The small differences make a threshold sensitive to two or three changed answers.

## Same passage-first representation on the 60 evaluation books

| How many regions? | Reads | Neural input | Complete at 48 | 112 | 224 | All |
|---|---:|---:|---:|---:|---:|---:|
| None | 0 | 0 | 482 | 840 | 1,042 | 2,364 |
| One | 1,800 | 276,616 | 609 | 883 | 1,066 | 2,558 |
| Two | 3,600 | 557,813 | 640 | 912 | 1,084 | 2,636 |
| Three | 5,400 | 839,384 | 660 | 927 | 1,096 | 2,683 |
| Four | 7,200 | 1,120,586 | 664 | 937 | 1,104 | 2,705 |
| Seven | 12,600 | 1,968,338 | 673 | 949 | 1,124 | 2,746 |
| All 32 | 57,600 | 9,010,677 | 675 | 952 | 1,122 | 2,749 |
| Transferred two rounds | 4,666 | 726,403 | 664 | 943 | 1,106 | 2,713 |
| **Check after every reply** | **4,368** | **679,227** | **665** | **944** | **1,108** | **2,717** |

Against three reads the selected reader recovered 88 misses and lost 54 earlier successes, +0.63 points [0.06, 1.22]. The largest gain was at 112 words, +0.94 points. Against 32 reads it gained 29, lost 61 and scored −0.59 points [−1.17, −0.06]. Against the older exhaustive reader it gained 187 and lost 206, −0.35 points [−1.48, 0.81]. The new memory often changes which question succeeds despite the small net difference.

## Which price should we use?

The comparison includes 560 fixed choices, with all earlier systems and six new memories. The prices below are for joint inputs on the same recorded observations, with one query-independent lottery allowed for the mixture. They omit the price of constructing or holding the selected memory. This gives expensive two-pass writers equal standing.

| Required evidence | Least fixed input | Least mixed input | Mixed input / adaptive |
|---|---:|---:|---:|
| At least 2,682, within 54 of the earlier exhaustive reader | 839,384 | 711,618 | 1.048× [0.540, 1.886] |
| At least 2,699, also within 54 of the best fixed score | 1,120,586 | 860,238 | 1.266× [0.825, 1.993] |
| At least 2,717, matching the selected score | 1,402,005 | 1,245,993 | 1.834× [0.801, 2.502] |

The best fixed score came from two Bekko passes and eight reads, 2,753. Requiring closeness to the best fixed score as well as the earlier exhaustive reader succeeded in 6,087 of 10,000 resampled book sets. At the selected input price the adaptive advantage over the best fixed mixture was +0.72 points [−0.29, 1.36]. On 25 draws no fixed mixture matched the selected score. The last row uses only draws in which it could. The intervals use book resampling with seed 201238. The reliable doubling criterion failed. [The next comparison](../POOL-LIVE.md) charges actual preparation, queries, decisions and delivery for distinct questions.
