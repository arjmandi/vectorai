# Why do the same prices buy a different amount of work?

[Earlier commitments](CROSSING.md) · [Definition of fixed plans](BEACON.md) · [Exact calculation](src/beacon_bound.py)

This is a **post-evaluation diagnostic**. The first transfer table already showed 1.868 and 4.165 reads with the same rule and 307 and 676 missing sources. Preserve all earlier settings and outcomes. Examine the main rule and the fixed controls using their recorded answers. Do not select or refit prices.

## Break down the difference

Partition each population into five disjoint groups using only the annotation and the original retrieval and cheap ordering. The first group has no source in the eight. Of the remainder, the correct source may be in the first three of both lists, only outside the first three in retrieval, only outside the first three in the cheap order, or late in both. Report the work of the main acquisition rule and the full reader's answer quality in these groups. The goal is to separate the changed prevalence of missing or late sources from the changed number of reads when the source has the same coarse position. It cannot establish causation.

Let each group's fraction be $p$ and its mean paid work be $c$, observed separately under the two collections. For every group report $(p_2-p_1)(c_1+c_2)/2$ and $(c_2-c_1)(p_1+p_2)/2$. Their sum is $p_2 c_2-p_1 c_1$ by expansion. Sum those contributions to recover the full cost difference. Use the same symmetric identity for a second partition using just present and absent. Do not assign a conditional mean in an empty group.

## What if we could see the source?

For each partition count cases where the true source was in the candidate pool, paid for, and selected. Compute how much work is spent before and after the first time we read the correct source, or on not finding the source. Reading the source does not identify it to the policy. For cases with a retrieved source, report F1 of that paid answer even when the policy did not buy it. Report an answer ceiling allowing a clairvoyant to choose the highest F1 among the cheap default and any of the eight expensive answers. This is the best possible on a question with the current answer list. It can choose the wrong source. Calculate a second ceiling requiring the correct source with zero credit for an absent one. Neither ceiling promises a realizable policy or an accurate human answer.

## Which fixed comparison matters?

The [original fixed F1 comparison](CROSSING.md) gives the best **average** F1 attainable with no more than the proposed mean work. It may lose badly on late or hard cases. Compute a separate exact minimum mean cost for a question-independent mixture among the 27 controls that simultaneously stays within one point of exhaustive reading on all four observed averages. Check a feasible mixture and a lower bound with rational arithmetic and compare the underlying entries with the public article totals. The choice of mixture can use final grades. An optimum for sample means is not an uncertainty guarantee. Keep the two questions distinct.
