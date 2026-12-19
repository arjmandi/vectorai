# Can another copy of the same words make room for an answer?

[Plan](../BANYAN.md) · [Proof](../THEORY.md#1042-can-moving-a-quotation-preserve-every-possible-earlier-hit-in-an-entire-book) · [Source positions](IRONWOOD.md) · [Counts](../results/banyan_val_totals.csv) · [Paired comparisons](../results/banyan_val_pairs.csv) · [Audit by question](../results/banyan_val_book.npz)

**No additional quote was possible in the 480 development questions for this starting reader.** The previous oracle held every original word in place. We repeated the whole-book search allowing any copy of a piece, including copies inside longer words. The revised path must still preserve every earlier address as it expands. Each original continuous fragment must remain visible as an unbroken string somewhere on the corresponding new display.

| Component | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Impossible even without a starting reader | 195 | 94 | 90 |
| Already possible while preserving coordinates | 198 | 297 | 334 |
| Needed an extra search for duplicate copies | 87 | 89 | 56 |
| Of those, impossible from forced locations alone | 86 | 88 | 55 |
| Impossible after considering the remaining alternatives | 1 | 1 | 1 |
| **New hits from moving the text** | **0** | **0** | **0** |
| Best direct among 43 choices | 198 | 300 | 336 |

Of the 232 extra searches across all widths, 229 ended when pieces with just one permissible location already used too many words. The largest set of options for a single required string had 186 locations. All searches finished. The resulting ceiling tied the strongest direct count at the short width and missed the other two. The mean gap was −0.347 points [−1.458, −0.208] after reselecting the direct controls in 10,000 paired book draws.

This is an impossibility result for one explicit guarantee, one anchor and the stated data. It does not show that the words cannot be reselected before the first display. An honest test of that alternative should retain the original benchmarks for loss of earlier words **within** the newly committed path. Relocating text also risks changing its meaning, even when the words match.

The [tests](../tests/test_banyan.py) check edge spaces, Unicode case changes, partial words and exhaustive activation choices for 120 small books. A separate example requires a replacement at another position. Original source checks, repeated construction and the public numerical replay agreed.
