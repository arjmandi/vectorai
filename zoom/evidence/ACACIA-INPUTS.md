# Can we list the ways an unknown quotation might appear?

[Study](../ACACIA.md) · [Frozen census](../ACACIA-INPUTS.md) · [Proof](../THEORY.md#1033-what-outcomes-can-the-words-on-the-screen-permit) · [480 input records](../results/acacia_val_inputs.csv) · [Executable checks](../tests/test_acacia.py)

**On development books, yes.** The same unknown quotation can occur in many different pieces of a book. Suppose three displays contain “east”, “west” and “east west”. There are eight binary triples, but only five are possible under literal matching. For example, “e” appears in all three. No quotation appears in just the first two. If the reader predicts probabilities of 90%, 90% and 10%, the estimates are inconsistent with the visible words. This check requires no knowledge of the answer.

## From 1,728,000 offers to 119,370 distinct displays

Each of 480 questions had three screens from each of 1,200 policies. Within a question, merge repeated views with the same physical word addresses. Keep different addresses separate even when text is identical.

| Quantity | Total | Median per question | Largest |
|---|---:|---:|---:|
| Distinct views offered at 48 | 24,646 | 47 | 147 |
| At 112 | 42,482 | 85 | 194 |
| At 224 | 53,789 | 110 | 224 |
| Union across widths | 119,370 | 237 | 551 |
| Different source pieces after breaks | 84,302 | 176 | 338 |
| Distinct possible success patterns | 621,457 | 1,257.5 | 2,574 |

An empty display was offered on 187 questions. A view with the same words at two widths counts once in the union. The final row describes which sets of displays could contain some unknown target. Each question includes the case where every display misses.

## What was checked?

The [index](../native/acacia.cpp) groups literal substrings with identical end positions. It records the displays that contain a piece of text. It never allows a target to cross an omission or passage boundary. The 480 inventories contain 19,435,304 source characters after merging identical pieces per question. Their bit sets would occupy 22,707,800 bytes. For the largest working array of membership bits the corresponding figure was 8,016,192 bytes for one question, excluding the text index and its transitions. The inventories were reconstructed on demand.

Every set matched exhaustive substring enumeration on 1,600 ordered pairs of tiny strings and 600 randomized examples. Additional tests include 222 displays, Unicode case changes, one-word fragments and passage boundaries. On every development question plausible probe strings were also searched directly. Both runs reproduced all source addresses and ordered pattern hashes.

Constructing the inventories from already decoded offers took 5.10 seconds in aggregate under concurrent work. The original book readers, preparation, decoding and audit time are outside that count. This gives no service speedup and no new result on correctness. The [finite correction rule](../THEORY.md#1034-a-certificate-at-any-numerical-stopping-point) concerns the average squared error of a set of probabilities. Selected excerpts can still fail.
