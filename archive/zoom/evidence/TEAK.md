# A verified grouping slips under half the arithmetic

[Design](../TEAK.md) · [Integer proof](../THEORY.md#913-which-full-rectangles-can-serve-the-entire-set-of-requests) · [Four intervals](../results/teak_summary.csv) · [Eight stages](../results/teak_stages.csv)

**Yes, rectangular groups of 32 can cross 50% in this case.** At seven sixteenths of passage work on the second development group, the best possible consumption is between **49.9720% and 49.9845%** of the rectangular full reader. The lower number is a proved lower bound. The upper one is an actual partition of all 2,048 passage pairs, twice, once for each half of the network.

The margin is just 1,308,721,152 multiply-adds out of 8,431,857,106,944 for full reading. Even free grouping would leave little room to spend on additional work. With a full reader that needs no padding, this schedule uses 51.77%. **The arithmetic result gives no twofold time guarantee.**

## The four comparisons

| Development group | Dense rows | Earlier partition | Lower bound | Feasible partition | Relative to unpadded full |
|---|---|---:|---:|---:|---:|
| Second | All padded | 50.1126% | 49.9720% | 49.9845% | 51.7713% |
| Second | Real rows | 48.6216% | 48.5976% | 48.6130% | 48.8546% |
| First | All padded | 49.8181% | 49.6545% | 49.7579% | 51.6245% |
| First | Real rows | 48.3678% | 48.3375% | 48.3527% | 48.6162% |

The [earlier partition](SEQUOIA.md) sorts on the outgoing width and tries local exchanges. The new calculation asks which rectangles can hold the whole population. Both prices include every paid key and value in [the two transmissions](POPLAR.md). Reordering between the two halves is allowed. Group size 32, width alignment eight, positions and attention calculations stay fixed. For compact dense rows the grouping changes only the attention cost.

## Why this bound is independently checkable

Take any set of rectangles that also contains every larger rectangle in both dimensions. Count how many items require a shape inside the set. They can only go into these rectangles. Divide by 32 and round up to get the required number of groups. It suffices to check these upward sets for integer counts. A [dynamic program](../THEORY.md#914-find-a-most-violated-rounded-capacity-in-one-pass-over-the-grid) finds a most violated requirement without listing all possible boundary curves.

The search solves linear relaxations, adds requirements and branches on fractional counts to find feasible assignments. Each [nonnegative price](../results/teak_bids.csv) for a requirement is an integer divided by 1,048,576. The [integer certificate](../THEORY.md#915-an-integer-proof-from-arbitrary-capacity-prices) adds the prices and a per-group correction so no shape is overcharged. It needs no assumption that the search converged. These finite bounds do not imply that either endpoint is the true optimum.

A separate check reads the [4,096 width triples](../results/teak_shapes.csv), reconstructs every cut and recomputes the charge of all [512 groups](../results/teak_groups.csv) directly. Each set of members uses local row numbers only. The public verification needs neither text, reader weights nor the search solver. The source verification also rebuilds the widths and matches the original positions. Both verified all 1,749 multipliers. The [201 tests](../tests/test_teak.py) include comparisons with enumeration of every upward set and all small partitions.

The time needed to find this narrow improvement would dominate an individual reader call. In an implementation, sorting, compact dense rows, intermediate traffic and the cost of the influence forecast must compete on elapsed time. The small gap remaining after the cheaper schedule is an argument for testing those larger costs first.
