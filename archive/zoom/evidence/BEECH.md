# Can we keep the exact word choice without writing down every phrase?

[Plan](../BEECH.md) · [Proof of the cuts](../THEORY.md#898-storing-only-word-cuts-within-a-block) · [Decision proofs](LIME.md) · [Index counts](../results/beech_index.csv) · [Times](../results/beech_summary.csv) · [Every exit](../results/beech_steps.csv)

**Yes. Preparation fell from 41.81 to 0.512 seconds and the prepared decision from 700 to 151 milliseconds.** Those are factors of 81.6 and 4.65 against the [previous exact implementation](PLUM.md). From a cold index at the stated starting point the combined reduction was 64.1×. On the same compact index, evaluating every allowable phrase took 770 milliseconds. The early tests accounted for a 5.12× speedup over that calculation.

The decision starts with five sets of already computed endpoint scores for each of 2,048 development questions. It ends at original wordpiece addresses. Retrieval, neural reading and delivering the text would be additional. The simple compiled endpoint maximum takes **28 milliseconds**. The word rule still requires 5.44 times as long on prepared data, with no reliable gain in human answer F1. The measured advantage is confined to the exact word-overlap decision.

## From 8.23 million candidate phrases to 420,370 internal slices

There were 303,735 wordpiece positions in 2,020 paragraphs. A gap containing an ordinary space permits a safe cut in the specific normalization used by the human scorer. When a quotation crosses those cuts we only need the tail of the first block, all complete intervening blocks and the head of the final one. Intervals within a block are stored separately. Equal substrings within a paragraph share a record.

| What we count | Quantity |
|---|---:|
| All intervals of up to 30 pieces | 8,233,356 |
| Blocks | 231,830 |
| Internal slices | 420,370 |
| Distinct records, including full blocks and side pieces | 292,809 |
| Logical index arrays with paragraph map | 12,090,300 bytes |
| Including reserved array capacity and compiled structures | 12,353,468 bytes |

Every original interval was independently normalized from its character offsets and checked against the ordered word sequence produced by the compact representation. All 85,317,156 normalized word occurrences agreed. The reported storage omits allocator overhead, temporary construction caches, caller objects, the source itself and the other reading models.

This index depends on the gaps in the text. [With 384 synthetic pieces](../results/beech_scale.csv), the number of internal slices was 384 for separated words, 768 in groups of three and all 11,085 with no separating spaces. The corresponding array counts were 15,364, 18,948 and 147,900 bytes. There is no universal compression factor.

## How the decision stops

The original maximum already wins any tie on expected word score. First consider the probability of that single interval. Next group other intervals that give it the same words and use the lengths of its rivals. Then compute how often each reference length and overlap count occurs. We can test that the proposal is optimal without seeing the identities of the remaining words. The last two controls reveal successively more of those identities. Any uncertainty that remains triggers the full search including all legal intervals with zero mass.

| Method | Early exits out of 10,240 | Final interval scores evaluated | Median ms | Range ms |
|---|---:|---:|---:|---:|
| Endpoint maximum only | — | — | 27.68 | 27.65–27.72 |
| Full expected word score | 0 | 26,303,624 | 770.29 | 767.69–779.18 |
| Test the original peak | 8,145 | 5,397,262 | 252.13 | 251.99–252.97 |
| Add remaining lengths | 9,096 | 3,066,243 | 199.92 | 199.02–202.39 |
| **Add overlap counts** | **9,904** | **968,752** | **150.54** | **148.78–155.98** |
| Add shared word identities | 9,936 | 881,195 | 147.56 | 147.36–147.91 |
| Add all occurrence probabilities | 9,982 | 731,468 | 144.65 | 144.22–150.04 |

The primary test saved 808 more full searches than the test using lengths. Its incremental speedup was 1.33×. The combined improvement over the original program also includes the change from Python batch handling to one compiled call. The earlier length test started from the modal **bag**. Here we retain the original **interval** as proposal to simplify tie handling. This explains why the counts need not be identical between the two studies.

## Resolution and verification

Across 26,303,624 eligible intervals, 225,761 received positive probability at 33,554,432 units. That count fell to 48,972 at 4,096 units and 23,747 at 64. At each resolution we compared the actual integer mass of every interval against the earlier calculation. There were zero differences. At all three resolutions every exact method matched every corresponding expected word address. The endpoint baseline reproduced its own reference. The reader can change its answer *between* resolutions. At 64 units 18 word choices differed from the finest output.

All methods used the same selected temperatures for the word choice. Preparation was measured once for this index. The displayed decoding ranges span five shuffled orders. The earlier program ran separately on this host. A different math library can change rounding near half an integer. The [numerical audit](../results/beech_check_weights.csv) checks this explicitly on the recorded data. These repeated scores do not constitute a fresh language test.
