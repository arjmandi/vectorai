# How wide must the search be before new evidence matters?

**A search with learned links reached the old 512-position completion rate at 275 positions. A single sum using those links reached it at 271.** The previous ranking itself reached its final rate at 431. At the half-width target of 256, the field was 0.77 percentage points short of the old rate. It took more work to produce its scores. These figures measure the number of candidates retained, not an inference speedup.

[Question and plan](../BREADTH.md) · [Earlier large-pool result](RECIPROCAL.md) · [9,216 points](../results/breadth_curves.csv) · [First crossings](../results/breadth_depths.csv) · [Bands](../results/breadth_bands.csv)

## Equal candidate budgets

Use all the sealed readings between 1 and 512. The mapped group has 1,861 requests. The difficult subgroup has 480 requiring four sources. Give each of 19 books equal weight when computing percentages. A correct answer to this retrieval task includes at least one full address for every required paragraph. There are no judgments of the resulting prose.

| Order | Complete at 256 | Complete at 512 | Four at 256 | Four at 512 | First match to Paid's 512, all / four |
|---|---:|---:|---:|---:|---:|
| Original | 75.22% | 79.34% | 47.27% | 55.45% | 435 / 435 |
| Paid, 64 neural reviews | 75.34% | 79.34% | 47.74% | 55.45% | 431 / 431 |
| Refill old vacancies | 75.59% | 86.91% | 48.00% | 73.65% | 345 / 347 |
| New marginal model | 75.23% | 86.23% | 49.59% | 74.94% | 324 / 293 |
| **Gradient** | **78.57%** | **90.12%** | **54.96%** | **80.39%** | **275 / 264** |
| One step | 78.40% | 90.18% | 54.72% | 81.21% | 274 / 263 |
| Incoming | 78.35% | 90.41% | 55.01% | 81.32% | 271 / 261 |
| First 64 paid, then Incoming | 78.20% | 90.41% | 54.60% | 81.32% | 272 / 262 |

**What did we get from the benchmark design?** The authors excluded very short paragraphs when constructing the questions. On the original 512 proposals, retaining all locations with at least 30 words left 372.5 on average. Filling only the vacant slots with Direct's best outside proposals improved four-source completion from 55.45% to 73.65%. Reordering with the learned links raised that value further, to 80.39% with Gradient. This evidence for links depends on what the alternative already knows. The large improvement over the original cannot all be attributed to the field.

**Can we protect the short view?** Keep the 64 highest-ranked locations of Paid. Extend from Incoming, skipping repeated locations. This preserves Paid at every earlier depth by construction. The combined reading got the same 394 completed four-source cases in total at 512 as Incoming, up from 269 for Paid. This comparison charges *both* sets of predictions. It was designed after observing large-budget results. It does not show that mixing the two models saves time.

## How uncertain is the size of the gain?

The 512-position gain of Gradient over the original was 10.78 points overall and 24.94 points on the four-source group. The corresponding individual 95% title intervals were [8.31, 13.42] and [18.88, 31.43]. We also looked across every depth, not just endpoints. A common bootstrap band covers the 20 specified difference curves using the maximum absolute centered change over both groups and all 512 widths for each resample. It has a radius of 9.89 percentage points. Against the equal-width original, the lower edge is positive for every width starting at 469 overall and 286 on four-source requests. Against Direct, the difference at 512 in the four-source group is 5.45 points [2.46, 8.43] individually. The wider simultaneous band includes zero. There is no demonstrated gain over Incoming from solving for the equilibrium.

To calculate first arrival, let $d_a$ denote the earliest rank of any copy of reference $a$, with missing rank 513. The complete-evidence curve of a question jumps at $\max_a d_a$. Its coverage curve jumps by $1/h$ at each $d_a$ for $h$ references. [The implementation](../src/breadth.py) reproduced all 60 earlier method, population and depth combinations, checking hit counts and both measures. The first attempt to combine the tables used the same field name for the One reader and the one-source group. We separated the column names before evaluating the curves. No settings changed.

Each physical address in this panel corresponds to at most one required source for its question. A reader who knew the answer key could put the marked addresses of its 512 first. For four-source questions at four or more addresses, this [ideal reordering ceiling](../results/breadth_bounds.csv) is therefore exactly the corresponding four-source completion at 512. The distance from 9.96% at 32 to the 80.39% ceiling for Gradient is the room remaining in **ranking**. Producing the final source list and finding the best few inside it require different experiments.
