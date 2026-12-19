# Can we compute the same ranking from distances alone?

[Question and controls](../GUTEN-CONTROLS.md) · [Earlier score audit](GUTEN-AUDIT.md) · [Per-book checks](../results/guten_controls_inputs.csv) · [Changed choices](../results/guten_controls_changes.csv) · [Recorded costs](../results/guten_controls_clock.csv)

**Yes, by keeping the same interaction law.** Independently computing ordinary distances recovered both scores and both selected locations in all 4,323,000 question-region pairs on 100 books. Omitting that distance signal entirely changed the 32-region reading list in 2,997 of the 3,000 questions. The first comparison tests mathematical equivalence. The second tests whether the signal affects what gets read.

## Same information, same calculation in another form

A word occurring in a book gives a location $p$. At distance $d=|x-p|$ the [earlier field](GUTEN-FIELD.md) decays according to

$$
u'(d)=-2u(d)/(t+d),\qquad u(0)=1.
$$

Multiplying by $(t+d)^2$ gives a derivative of zero for the product and therefore $u(d)=(t/(t+d))^2$. The [independent implementation](../src/guten_controls.py) looks up the closest occurrence on either side of each candidate position. It combines decays at 18 and 72 words in proportions 0.35 and 0.65, multiplies by the same rarity weight, and adds the products for every distinct pair of query stems. A second version omits the products. Both consider each region's two ends and all occurrences as in the [original derivation](../GUTEN-FIELD.md). The earliest tied position wins.

Across **12,083,122 book words**, the largest absolute difference across 8,646,000 scores was zero. Both location arrays agreed in full. All passage rankings, chosen regions, parent addresses and fused scores for the original method matched the previous records. Changing to the closed formula left every one of these choices unchanged. This result rules out any difference in inputs to the frozen readers from these two implementations. The original software already exploited the law analytically. Neither version invokes a second AI to draw the field.

## What must be recomputed?

Each method chooses 20 whole passages and 32 local regions independently. A change counts a question where the set differs. Replacements count individual new entries across 60,000 passage slots or 96,000 region slots. The first column records changes at the very first rank, before any reranking.

| Change from original | First different | Passage sets changed | Passages replaced | Region sets changed | Regions replaced |
|---|---:|---:|---:|---:|---:|
| Direct formula | 0 | 0 | 0 | 0 | 0 |
| Omit proximity entirely | 338 | 2,869 | 6,495 | 2,997 | 15,435 |
| Omit pair products | 30 | 1,096 | 1,198 | 1,963 | 3,219 |
| Gaussian, 175 words | 277 | 2,830 | 6,091 | 2,994 | 15,616 |
| Gaussian, 36 words | 219 | 2,746 | 5,449 | 2,982 | 13,146 |

The Gaussian controls use all occurrences in an adaptation of [Lv and Zhai's positional language model](https://www.cse.iitb.ac.in/~soumen/readings/papers/LvZ2009positional.pdf#page=3). The [C++ calculation](../native/guten_plm.cpp) was checked against a dense sum. A reference ranking was unnecessary for any new choice. The [builder](../experiments/guten_control_inputs.py) checks historical receipts only after constructing the lists. Repeating the construction reproduced all 100 content digests.

The host pass starting with existing book encodings and lexical scores took 53.52 seconds across books, of which 2.64 seconds covered both direct distance calculations and 16.76 and 11.21 seconds covered the Gaussian choices. The counters include distinct operations and ran with concurrent jobs. They exclude the encoder, model reading and the rest of the service.

**Interpretation.** Borrowing the earlier neural results would answer only how the final score uses a prior. A fair estimate of the initial signal's contribution to final retrieval requires paying for new predictions on each method's own lists. None of the counts above measures quality or an inference speedup.
