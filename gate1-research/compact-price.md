# Minimum bytes for a fixed path of measurements

**The hardest path costs 448 bytes with the field and 446 with a single direct update.** No document in this development set needs more than 448 bytes to preserve all the original observations under either law. The direct update costs the same or less on every version. A two-byte change to the cap can exclude one law from an exact-transmission test without establishing anything about the necessity of the missing observations for a particular answer.

[Path prices](compact-price.json) · [Results](compact-prices.csv) · [Intervals](compact-price-comparisons.csv) · [Pricing](compact_price.py) · [Paired method](compact_prices.py) · [Proof implementation](dyadic_price.py) · [Exhaustive small tests](test_dyadic_price.py)

## What is the minimum over?

Fix the entire 512 B measurement path, a [probability model](sign-refresh.md), the [packed header](compact.md), the ordered region code, the 16-bit binary probability rule and a byte-aligned dyadic index. Use a single record. The sole variable is the width of the index. This minimum is specific to that representation and numerical implementation. It is not a lower bound for all possible records or for reconstructing contextual embeddings.

Let the final interval be $[a,b)/2^m$. At $t$ bytes of index, a candidate $k$ must satisfy

$$
 a\,2^{8t}\le k\,2^m < b\,2^{8t}.
$$

The smallest possible candidate is $k_t=\lceil a\,2^{8t}/2^m\rceil$. It is sufficient to check the strict right inequality for that one integer. Every feasible grid point remains feasible on the next grid, since $256k_t$ represents the same point there. At $t=\lceil m/8\rceil$ the left endpoint itself is on the grid. Binary search therefore returns the first feasible $t$, including zero if appropriate. Repeating the test one bit at a time gives the same answer after rounding up to bytes. The [small test](test_dyadic_price.py) enumerates rational grid points independently, including equality at the right boundary. The grid calculation uses exact integers after the numerical forecasts are fixed.

## Exact paired budgets

The same 20 records are four independently written versions of each of five seen development sources. For each program sum the individual header and region charges and the minimum index bytes above. The direct minimum is computed by actually pricing each of seven eligible profiles. A mode index is already paid. This cost need not select the same direct program as the squared state objective in a fixed-size packet.

| Program | Mean sign bits before byte rounding | Mean total B | Largest total B | Complete at 448 B | Complete at 416 B |
|---|---:|---:|---:|---:|---:|
| Public prior | 1,449.70 | 447.20 | 476 | 13/20 | 0/20 |
| Field | 1,133.55 | 407.55 | 448 | 20/20 | 12/20 |
| Single direct update | 1,115.20 | 405.40 | 446 | 20/20 | 12/20 |
| Eight phase steps | 1,131.35 | 407.40 | 448 | 20/20 | 12/20 |
| Minimum across direct programs | 1,115.00 | 405.35 | 446 | 20/20 | 12/20 |

With the original 32-byte header both the field and single update fit 16/20 at 448 B. The hardest field packet is the swapped-left-words version of development source two, with 282 B of regions and a 1,226-bit index rounded up to 154 B. The direct update needs 1,213 bits rounded up to 152 B. The other three versions of this source cost 446, 446 and 447 B with the field. The narrower grids make a difference even though the mean cost has ample slack. At 416 B the two laws lose the same eight complete streams. This is a rate diagnostic on selected budgets.

Across 10,000 paired source draws at seed 612440, recomputing the strongest direct rival each time, the field spent 2.15 additional bytes [1.10, 3.75] per version relative to the best fixed program and 2.20 [1.10, 3.90] relative to direct selection. The simultaneous intervals over ten descriptive comparisons were [0.90, 4.50] and [0.90, 4.70]. The field's signed success margins at both caps were 0 [0, 0]. The uncertainty concerns these five sources only. Neither this calculation nor an all-sign match certifies the final word projection. Check by writing and reading actual packets.
