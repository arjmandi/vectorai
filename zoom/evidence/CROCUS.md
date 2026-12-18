# Can one observation check several excerpts?

[Study](../CROCUS.md) · [Direct comparison](../CROCUS-ORDERS.md) · [Proof](../THEORY.md#934-exact-information-from-a-check-covering-several-excerpts) · [Next test](ZINNIA.md)

**Yes. On 1,800 questions the strongest six-screen policy used 4,341 perfect checks.** Exactly the same comparisons previously needed 6,177 [single-interval checks](VIOLET.md). There is a trade-off. When paying for words alone, one interval at a time was still cheaper.

For each question the earlier proposed reader and a competing reader show passages at 48, 112 and 224 words. The task is to determine their three differences in complete literal support. The principal comparison keeps the best earlier competitors at each level, with 69 positive and 105 negative differences across 5,400 pairs of displays. Only 157 questions ever have a nonzero difference. The verifier has to determine the right differences on **every** possible input. Only 52 requests could be settled by geometry alone.

## Exactly what one bit tells us

An ideal yes means that one complete occurrence is wholly in at least one of the proposed excerpts. A yes gives no particular occurrence. A no eliminates the possibility for every excerpt in that call. Overlapping cuts never form one longer excerpt. Charge the union of positions within a call and charge again on later calls. The cap is 224 positions on each call. There can be zero, one or several true occurrences. The online algorithm has only a frozen location forecast and the replies it pays for.

| Price, minimized separately | Best of 720 fixed orders | Order chosen for each question | Adaptive screens | Earlier single-interval reader | Minimum with hindsight |
|---|---:|---:|---:|---:|---:|
| Calls | 5,067 | 4,493 | 4,341 | 6,177 | 2,341 |
| Loaded word positions | 483,347 | 440,327 | 437,245 | **317,250** | 179,946 |
| Words plus 64 per call | 835,165 | 749,674 | 736,046 | **732,492** | 330,927 |

The adaptive screen reader saved 0.084 calls per question [0.068, 0.102] against the best nonadaptive comparator with early stopping and reuse of implications. The word bill **grew** by 66.66 words per question [60.29, 73.37] compared with the earlier reader. At the combined price the estimated change was a loss of 1.97 units per question. Its interval includes zero. We reselected the best competitor within 10,000 paired whole-book draws.

The three minimum columns are individual lower bounds attainable with correct locations known in advance. Even unlimited width only drops these to 2,030, 177,820 and 309,173, respectively. A competitor using 4,493 calls already costs less than twice the minimum at the stated cap. The same holds for the 317,250-word control. The combined price still left room for a twofold reduction before the [expanded experiment](ZINNIA.md).

## Checks and charges

The exact certificate and stopping test agreed with independent exhaustive calculations on 34,560 small cases and 133,248 histories, including overlap and passage boundaries. On the main contrast, forming the forecast input took 0.20 s, converting it to grade probabilities 3.15 s and initializing the screen calculation 0.16 s. Choosing the best order took an additional 1.33 s. The adaptive optimization took an additional 0.29 s. Multiple diagnostics ran on the same machine. These calculations are for **measuring a comparison**. They neither include real answer inference nor show a service speedup.

[Small exact cases](../results/crocus_exact.csv) · [Every price](../results/crocus_summary.csv) · [Paired uncertainty](../results/crocus_paired.csv) · [Per-book bounds](../results/crocus_bounds.csv) · [Every policy](../results/crocus_books.csv) · [All 720 orders](../results/crocus_permutations.npz) · [Time](../results/crocus_times.csv)
