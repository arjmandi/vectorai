# How much is it worth learning what the next passage says?

[Planning model](../CEDAR.md) · [Precision experiment](../CEDAR-PRECISION.md) · [Mathematics](../THEORY.md#842-measuring-the-value-of-an-unseen-answer) · [Readers](../results/cedar_summary.csv) · [Reproduce](../REPRODUCE.md#jp-estimate-the-value-of-buying-more-evidence)

**Choosing where to spend a reading budget helped.** The new planner made 3,952 neural reads and found 2,701 complete quotations. Giving the same counts to random questions within each book would yield 2,629.5 on average. Its advantage of 71.5 complete quotations had a paired interval of 37.1 to 107.1. The advantage over a stronger competing method was smaller.

## An example of the decision

A question might have one obvious passage. Another has three competing passages. Reading even the obvious one could help with the exact words. On the other question the reader might benefit from comparing several replies. To put a value on each purchase, the planner imagines how a likely reply would change the probability of finding the useful region. It subtracts a price per observation and can buy nothing.

The mathematical model assumes one useful region, equal prices and independent observations with a positive or negative drift according to whether the candidate is useful. It awards partial credit for selecting the right region without paying for a joint read. [The ordering proof](../THEORY.md#843-when-the-best-batch-is-a-prefix) applies to that model. Exact expectations can be obtained without enumerating all sequences of replies. The underlying reader can return several supporting phrases, and a real purchase can help or hurt more than predicted.

We compared [1,836 configurations on the validation books](../results/cedar_validation.csv). The selected policy decides at most twice. It can stop before the first read, otherwise it buys one observation and chooses the remaining count up to a total of eight. With eight bins per hypothetical observation it found 701 hits on the 1,440 validation excerpts. The chosen rule used a temperature of 0.75, a separation of three, 90% credit for a correct but unread choice and a price of 0.06. It bought at least one observation for every question, despite being allowed to skip all of them.

## The same 60 books and 5,400 excerpts

| Decision rule | Hits | Neural reads | Joint input tokens |
|---|---:|---:|---:|
| Never read | 2,364 | 0 | 0 |
| Two fixed | 2,636 | 3,600 | 557,813 |
| **New decision twice** | **2,701** | **3,952** | **613,992** |
| New decision after each | 2,706 | 4,078 | 632,840 |
| Earlier decision after each | 2,717 | 4,368 | 679,227 |
| Earlier decision twice | 2,713 | 4,666 | 726,403 |
| Three fixed | 2,683 | 5,400 | 839,384 |
| Four fixed | 2,705 | 7,200 | 1,120,586 |
| New one-batch decision | 2,740 | 7,514 | 1,173,265 |

Compared with the earlier two-round rule, the new one cut joint input by 15.5%, gaining 24 successes and losing 36. Against three fixed reads it gained 64 and lost 46. Against four, it gained 52 and lost 56. This is a **quality and input** tradeoff. The stored observations allow a separate causal replay that exposes only paid replies. Their cost in live batches is a further measurement. [Paired changes at each width](../results/cedar_changes.csv) · [Allocation by read count](../results/cedar_allocation.csv)

The [shuffle test](../results/cedar_shuffle.csv) preserved the number of reads in every book. None of 10,000 permutations matched 2,701. The exact expected token bill was 613,356, just 636 below the actual bill. The shuffle therefore changed the assignment substantially while keeping mean token cost close. It does not impose an identical token allowance.

## How strong is the competing reader?

At 613,992 joint input tokens, the best [mixture of fixed counts](../results/cedar_mixtures.csv) on the same memory would reach 2,645.38 in expectation. The gain was +1.03 points [0.40, 1.58]. Against 1,418 fixed alternatives with different memories and network sizes priced by principal multiply-accumulates, the gain was **+0.46 point [−0.60, 0.99]**. These are different comparisons. The second includes models that can spend more tokens for the same arithmetic.

| Work and comparison | Floor | Fixed mixture cost divided by new cost |
|---|---:|---:|
| Joint tokens on the same memory | 2,682 | 1.36× |
| Same memory, stricter target | 2,696 | 1.64× |
| Arithmetic across all fixed policies | 2,682 | 1.10× |
| All policies, stricter target | 2,699 | 1.39× |

The planner cleared 2,699 by just two. Compared with the original 2,736 reference, the quality change was −0.65 point [−1.91, 0.59]. In only 2,560 of the 10,000 book resamples did it meet the stricter target from the expanded arithmetic comparison. There is no reliable twofold gain here. [All prices and uncertainty](../results/cedar_prices.csv)

A solver told the grades of every future prefix could reach 2,682 with [30,836 tokens](../results/cedar_oracle.csv), or 2,975 successes with 112,701 tokens if limited to eight reads. This is an upper bound on opportunity. It includes the answers before the decision. Expanding the prefix limit from eight to 32 adds only six to this upper bound. Most of the room for improvement is in identifying the right cases.

## Does changing the resolution help?

Here the field is the distribution of possible changes in a reader’s belief. A resolution of one records no distinction between possible replies. Increasing resolution creates more bins for forecasting how helpful the next reply might be. Every other parameter stays fixed. The actual paid observations are the same neural outputs whenever two policies buy the same regions.

| Bins | Questions with no read | Reads | Tokens | Complete quotations |
|---:|---:|---:|---:|---:|
| 1 | 734 | 1,096 | 167,375 | 2,457 |
| 2 | 0 | 3,596 | 558,422 | 2,678 |
| 4 | 0 | 3,916 | 608,418 | 2,693 |
| 8 | 0 | 3,952 | 613,992 | 2,701 |
| 16 | 0 | 3,967 | 616,180 | 2,703 |
| 32, 64 or 128 | 0 | 3,971 | 616,814 | 2,703 |

The [first refinements](../results/cedar_resolution.csv) helped chiefly by changing what the reader bought. From eight to sixteen, fifteen questions received a different budget and only two more excerpts succeeded. No further successes appeared through 128 bins. This is a change in the planner's prediction followed by a change in computation. It does not establish that finer arrays contain more of the original text at equal cost.

The [original numerical guarantee](../results/cedar_precision.csv) reproduced every 128-bin decision of all four selected readers. For one-step planning it reduced the number of hypothetical events by 19.88×. For the primary two-round policy it spent 5.26 million events to save a direct scan of 3.46 million. Stopping as soon as the same count won at two successive resolutions spent only 221,232 events but changed 103 plans and 43 actual actions on the reference states. [Stopping levels](../results/cedar_levels.csv) · [Error radii](../results/cedar_radii.csv)
