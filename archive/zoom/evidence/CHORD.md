# Can a local comparison replace a quarter of a trillion checks?

**We brought two previously impractical fields to a million positions.** The count of candidates for first place fell from a calculated 250,001,000,000 to a measured 500,003 in one case. Preserving additional answers required more work. The complete search evaluated 2,000,000 different pairs. The earlier quadratic count was derived from the rule and checked at small sizes, without attempting the full quadratic run.

[Study plan](../CHORD.md) · [Proof and counterexample](../THEORY.md#525-a-single-interpolation-that-suppresses-one-endpoint-for-every-mixture) · [Prior study](CENSUS.md) · [Implementation](../native/chord.cpp)

## Why it works

Hold one endpoint of a proposed quotation fixed. Look at moving the other endpoint one word left or right. Under two testable conditions, an average of the two neighbors is at least as good as the original **for every forecast of the number of quotations**. This rules out that interval as the one best answer. If both neighbors tie, the shorter one wins. We still have to look for any interval that can be worth adding to a list. A separate calculation limits that work for a fixed minimum price.

## Measured search at a million positions

| Endpoint field | Earlier candidates for first place | New candidates | All pairs evaluated | Rows stored |
|---|---:|---:|---:|---:|
| Uniform | 1 | 1 | 1,999,998 | 1,000,000 |
| Six isolated peaks | 1,000,000 | 1,000,000 | 1,000,012 | 6 |
| Independent Gaussian | 1,662,411 | 1,615,425 | 2,207,124 | 770,824 |
| Equal and opposite slopes | 1,000,000 | 2 | 1,999,999 | 1,000,001 |
| Final opening lowered | 2,999,997 | 4 | 1,999,999 | 1,000,002 |
| Second opening lowered | 1,999,999 | 1,000,001 | 1,999,999 | 1,000,001 |
| Middle opening lowered | 250,001,000,000 calculated | **500,003** | 2,000,000 | 1,000,002 |
| Unequal slopes | 500,000,500,000 calculated | **1,000,001** | 1,999,999 | 1,000,001 |

[All counted operations and storage](../results/chord_fields.csv) · [Earlier measurements](../results/census_compact_fields.csv) · [Analytical checks](../results/chord_rules.csv)

The central-change example needed 32,000,064 bytes of useful rows, with 40,000,080 bytes in the actual result arrays. That still exceeds the 16 MB input scores. The high-precision supply of endpoint scores remains an independent expense. These are algorithmic counts, with a price floor of 0.20. No timing ratio can be inferred from them.

## What carried over to text?

On the [1,574 reserved questions](../results/chord_real.csv), the earlier rule evaluated 576,868 pairs and this one evaluated 552,672, a 4.19% reduction. The stored count changed from 6,662 to 6,661. All 25,184 answers agreed. There were also zero changes in 1,024 decisions against exhaustive calculation on 64 of these requests and [288 on short synthetic inputs](../results/chord_dense.csv). These are exact source addresses from previously computed MiniLM scores. Merging repeated names requires a different calculation.

## Where it breaks

We changed both log scores to smooth concave quadratics. Every pair survived the local rule. This was measured through 1,024 positions and proved for the larger test sizes. Even a very smooth field can require a different strategy. The [previous limitation](CENSUS.md#where-does-the-saving-break) has been removed on the original two examples. A general bound is still missing for this strategy. A [subsequent search with a specified forecast](CROWN.md) gives a subquadratic alternative.
