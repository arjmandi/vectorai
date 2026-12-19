# How much faster is a reusable suffix?

On **57,950** changes of visibility in 24 chapters, reusing matches to the right as well as the left took **15.12 ms** against **33.25 ms** for the faster of two matched controls. This **2.20×** ratio includes turning tokenized words into integer codes. All three routines returned the same arrays. The gain concerns a small part of preparing training targets. A book reader will never run this procedure to answer a question.

[Plan](../SPLICE.md) · [Derivation](../THEORY.md#744-when-does-it-pay-to-keep-both-sides-of-an-ordered-reading) · [Controls](../native/ordered_alternatives.cpp) · [Join](../native/ordered_margins.cpp) · [Rebuild](../REPRODUCE.md)

## A fair comparison

The preliminary [comparison](../results/distinction_margins.csv) took 1.70 seconds for the older routine and 0.017 seconds for the new routine. The older code was also measuring how neighboring passages interact. All three procedures below return just the original scores and the change attributable to each unit.

| 24 chapters, total time in milliseconds | Integer scores on both sides | Bits with replay | Bits on both sides |
|---|---:|---:|---:|
| Start with tokenized words | 421.79 | 33.25 | **15.12** |
| Start with integer codes | 413.29 | 26.59 | **8.17** |
| Sum of prefix allocations in bytes | 4,368,484 | **0** | 145,840 |

The first and third methods reuse the optimal scores up to and after each proposed change. Both exploit the exact [split identity](../THEORY.md#742-joining-two-ordered-matches-with-a-short-table). The third uses [Allison and Dix's recurrence](https://www.cantab.net/users/mmlist/ll/Publications/1986IPL/) for its rows and an eight-position table for joining them. The second uses the same recurrence, keeps one shared prefix and replays the remaining visible words only when the prefix changes. It saves the entire prefix allocation. The allocations exclude all working memory for term masks, lookup tables, temporary buffers and the inputs and outputs.

We warmed each routine, then timed five independently shuffled rounds. Times are medians of the five totals, allowing us to compare the same work. Against replay, the five individual ratios for tokenized words ranged from 2.17× to 2.30×. With preassigned codes the ratio of medians was 3.25×. The join won on all 24 examples under both definitions. All saved hashes of first differences matched. They cover 19 masks on the first qualifying chapter and first account of each sampled training book. The selection favors shorter chapters and accounts. One CPU thread ran alongside an unrelated GPU workload.

## Where the gain can disappear

The [stress cases](../results/splice_cases.csv) use 96 units, five masks and reference lengths 1, 64, 65, 1,025 and 8,193. With a four-word vocabulary, the join was 5.40× as fast as the faster alternative in aggregate from tokenized words. With 151 possible words the ratio was 4.43×. With a vocabulary of 35,000 it fell to 1.23×. Replay won four of those five sparse cases. Only the longest case reversed the aggregate. All 7,200 artificial changes agreed exactly.

Across all 128 training books, producing the three families of training targets, constructing their masks and saving the sample took about 15 seconds. The three model fits took over 214 seconds. Faster labels alone can do little to change the cost of the whole study.

[All totals](../results/splice_summary.csv) · [1,170 timing records](../results/splice_times.csv) · [Training stages](../results/distinction_training.csv) · [Fitting](../results/distinction_fit.csv)
