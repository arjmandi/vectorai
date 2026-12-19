# Did the location field cause the final book result?

[Comparison plan](../GUTEN-CONTROLS.md) · [What the distances reproduce](GUTEN-CONTROLS-INPUTS.md) · [Independent score check](GUTEN-AUDIT.md) · [All comparisons](../results/guten_controls_comparisons.csv) · [Counts by book](../results/guten_controls_books.csv)

**Only part of it.** When we removed the location signal and let the reader choose all its passages again, correct first results fell by 22 out of 3,000. Replacing the signal with a conventional Gaussian location score kept the same total, 2,001. These are exploratory comparisons on the same 100 books. The first result supports the use of positions. The second leaves no observed lead for this particular field over the strongest tested positional alternative.

## What did we change?

Each question named its book. The reader ranked passages using two lexical and two dense signals at the initial stage. Its additional location score weighted nearby clues, rewarding combinations. Each method received its own top twenty passages and 32 local regions per question. Each paid for the same four kinds of downstream scoring using the original models. No later method could see which choices worked for another. We kept the original book order and used a frozen random order of methods within each title.

We compared the original with omitting the location calculation, dropping only its interaction terms, and two adaptations of [Lv and Zhai’s Gaussian positional language model](https://www.cse.iitb.ac.in/~soumen/readings/papers/LvZ2009positional.pdf#page=3). The Gaussian calculation propagates all occurrences. It uses the same book regions, words and other retrieval signals. We tested both the 175-word bandwidth motivated by the paper and a preselected 36-word bandwidth for the shorter regions here. These are local adaptations. The original paper’s TREC results and our book scores measure different tasks.

## What did the reader find?

| How we used positions | First result before neural reading | Change just the final prior¹ | First result with independent choices | First passage, mean words |
|---|---:|---:|---:|---:|
| Original location score | 1,840 | 2,001 | **2,001** | 363.3 |
| Four signals only | 1,740 | 1,980 | 1,979 | 362.0 |
| Additive locations | 1,843 | 1,999 | 1,994 | 362.7 |
| Gaussian, 175 words | 1,820 | 1,994 | 1,995 | 362.1 |
| Gaussian, 36 words | 1,829 | 1,997 | **2,001** | 360.9 |

¹ The middle column holds the original neural observations fixed. It is an attribution diagnostic. Only the next column gives every search rule its own inputs and complete reranking.

In the 36-word Gaussian comparison, the methods succeeded together on 1,970 questions. Each recovered another 31 the other missed. A hypothetical chooser told which method worked could raise 2,001 to at most 2,032 by choosing one of these two answers. A tie in totals leaves room for different behavior on particular questions.

| Original less comparator | Gains | Losses | Difference, points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Omit location, before reranking | 136 | 36 | +3.33 | [+2.60, +4.10] |  |
| Omit location, after independent reranking | 52 | 30 | **+0.73** | [+0.17, +1.33] | [+0.10, +1.40] |
| Strongest of omission and both Gaussians | 31 | 31 | **0.00** | [−0.53, +0.43] | [−0.60, +0.50] |
| Gaussian, 36 words alone | 31 | 31 | 0.00 | [−0.50, +0.53] |  |
| Additive alone | 9 | 2 | +0.23 | [+0.03, +0.47] |  |

The two primary tests use simultaneous percentile limits adjusted for two comparisons. We resampled whole books 10,000 times and reselected the best competitor within each draw. We also let the comparison use all 21 eligible combinations of the three direct search rules and seven reading choices. It reached the same top result. At ranks 2, 5, 10 and 20 the difference from the strongest direct choice was −0.07, −0.20, +0.10 and +0.07 points. Every interval at those ranks includes zero. A zero observed lead does not establish equivalence.

## What counts as a hit?

The passage must contain the supplied quotation under the earlier literal rule. Of all 3,000, only 2,474 have such a match somewhere in the released passages. We kept the rest. The correct generating passage can lack the literal string. Measuring that different outcome gave 2,455 first results for the original and 2,456 for the 36-word Gaussian. Only **14, 93 and 449** original successes fit whole within 48, 112 and 224 words. The corresponding Gaussian counts were **14, 92 and 448**. This compares retrieval, leaving faithful nested answers unproven. [Every outcome](../results/guten_controls_outcomes.csv).

## What did it cost, and was the comparison repeatable?

Each of five arms scored 348,000 requested pairs. Long inputs sometimes required multiple calls. Altogether they used 1,763,513 calls, 393,306,355 real input tokens and 403,010,576 padded tokens. The neural stages consumed 5,678 seconds in aggregate under variable background load. The [stage costs](../results/guten_controls_work.csv) exclude earlier book encoding, search plan construction and delivery. They cannot establish a service speedup.

An interruption left 87 fully scored books and part of another. We verified each completed file and resumed only missing observations. All 444,000 numerical entries compared to the archived original outputs matched. We also checked the complete ranks of the historical original and the initial four-signal ranking. We rebuilt the rankings from all saved outputs before grading and recomputed the grades. The other four neural arms each ran once. [Fresh observations](../results/guten_controls_measurements.csv) · [Original comparison](../results/guten_controls_repeat.csv) · [Raw ranking receipt](../GUTEN-CONTROLS-READ.sha256).

**What should we keep?** Keep the positional signal as an option in the evidence reader. Direct distance arithmetic also reproduced every original peak and location across 4,323,000 regions. Neither the second AI generator nor the compact attention memory entered these comparisons. This result cannot justify spending more on either one.
