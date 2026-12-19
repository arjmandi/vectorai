# Can we keep every previous hit while improving some answers?

[Plan](../DOGWOOD.md) · [Why the forecast needed a safeguard](ACACIA-DECISION.md) · [Proof](../THEORY.md#1038-what-change-of-words-guarantees-preservation-of-an-unknown-quotation) · [Limits](../results/dogwood_val_limits.csv) · [Changes](../results/dogwood_val_changes.csv) · [Paired comparisons](../results/dogwood_val_pairs.csv)

**Only slightly in the current menu.** Fix the uncorrected coupled reader on 480 development questions. Protect *all possible quotations* in each of its three displays, without seeing the target. Then select among the remaining paths using the corrected estimates. The reader recovered every additional marked quote that even an oracle could recover under this restriction. This was zero, one and two extra hits. The same ceiling held when we required preserving the exact original coordinates.

| Complete quotes / 480 | 48 | 112 | 224 |
|---|---:|---:|---:|
| Original joint decision | 198 | 296 | 330 |
| Earlier correction without protection | 192 | 298 | 333 |
| **New decision preserving every possible literal hit** | **198** | **297** | **332** |
| Best possible in the protected menu, given the marks | 198 | 297 | 332 |
| Best possible in the unrestricted menu, given the marks | 245 | 344 | 362 |
| Strongest of the previous 43 direct choices per width | 198 | 300 | 336 |

The direct methods still lead at two widths and tie at the third. The mean advantage over the original was only +0.208 points [0.000, 0.556]. Against the 43 direct choices reselected within 10,000 paired book draws it was −0.486 [−1.597, −0.347]. These results are exploratory. They fall short of the positive lower limits required for semantic zoom.

## Why did all those options help so little?

Protecting every original position allowed 23,791 triples. Allowing repeated literal copies elsewhere increased that count to 24,198. In 247 of 480 cases there were at least two legal triples. At 48 words a replacement could show a strictly larger set of possible phrases for 132 questions. **None** of the added strings solved a previously missed mark. The primary changed 71, 52 and 72 displays without losing a hit. For the other six nested anchors the [same test](../results/dogwood_val_limits.csv) distinguishes the effect of the starting choice from the freedom to improve it.

The independent reader chose each width separately. A nested path retaining its positions existed on 109 questions. Preserving its literal strings raised that to 116. No nested path anywhere in this menu could simultaneously cover the literal union of the 43 direct choices for a single question. The same held for the union of 1,200 proposal policies. These are limits on **this menu**, without any assumption about the correct answer.

## What was checked?

The outcome membership test and an independent search for entire contiguous pieces had to agree. No substring was allowed to cross a source break. Every expansion retained its earlier positions, even when replacing a baseline piece with a copy elsewhere. All 28 protected policies had zero lost literal marks relative to their own starting readers at each width. [Decisions](../results/dogwood_val_placed.npz) were frozen before the [outcomes](../results/dogwood_val_graded.npz) were checked. Tests compare all choices and counts against [exhaustive enumeration](../tests/test_dogwood.py). The guarantee does not cover negation in new surrounding text, a person's interpretation or a free-form generated answer.
