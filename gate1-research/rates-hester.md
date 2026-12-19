# Why did one more bit per position change Devin Hester to Devin Hilk?

**One observed sign reversed the answer.** In [passage 8](turn-held/008-13.json) of the cased experiment, the question asks who caught the longest touchdown pass in the second quarter. Both rates found the correct piece interval $[85,88)$. At 290 bytes the field answered **Devin Hester**. At 312 bytes it answered **Devin Hilk**. The strongest direct policy on the whole panel chose an independent row model for this passage and kept the correct name. Only four of 172 pieces were wrong in the larger field record, down from thirteen in the smaller one.

[Question replay](turn-held-13-examples.json) · [Crossed observations](rates-hester.json) · [Single-bit check](rates-one-sign.json) · [Isolated readout](rates-one-sign-full.json)

This is a selected failure on scored data. The [full comparison](turn-held-13.md) remains unchanged. No altered packet is eligible. Changing one bit chosen with knowledge of the failure does not demonstrate a writer that knows which bit to change on a new input.

## Two explanations

1. A longer observation stream might have made a repeated word dominate the local evidence. This explanation requires at least one other position sending a recurrence message.
2. The writer changed its allocation. A newly acquired sign might contradict the intended public direction. Holding the allocation fixed and removing the added signs should then restore the old first choice. Reversing the implicated sign alone should be sufficient if subsequent measurements and the rest of the reader do not undo it.

The [12-bit field](turn-held/008-12.json) used scheduling gain 6. The 13-bit field used gain 12 and the 13-bit direct selector used gain 6. All three used one rotation and likelihood slope 12. Each paid 32 header bytes and 153 region bytes. The two budgets leave 840 and 1,016 sign bits. The [crossed test](rate_signs.py) restores each high-rate body and its 840-bit prefix with valid lengths and checksums. The smaller gain-6 body exactly matches the deployed low-rate body. This works here because the integer sign scheduler's earlier choices are independent of its stopping time.

| Gain | Record | Signs at position 87 | Log odds, *ester* over *ilk* | Winner with local map | Winner with field |
|---:|---:|---:|---:|---|---|
| 6 | 290 B | 6 | +11.435 | ester | ester |
| 6 | 312 B | 7 | +11.483 | ester | ester |
| 12 | 290 B | 8 | +6.395 | ester | ester |
| 12 | 312 B | 9 | −0.449 | ilk | ilk |

Position 87 is the only member of its region. For the [recurrence law](repeat_law.py), its incoming set is empty and its unnormalized posterior is exactly local likelihood times prior, independent of all message states at every depth. That rules out recurrence as the explanation at this site. It leaves the later contextual blocks and readout to check.

## The ninth measurement

For sign $s\in\{-1,+1\}$ and expected coordinate $z_a$ of a public alternative, the sign likelihood contributes $\log\sigma(12sz_a)$ up to a common constant. The alternatives have equal prior mass. At gain 12 the extra measurement uses axis 47. Its observed sign is positive, while the public coordinates are −0.5703125 for *ester* and +0.619140625 for *ilk*. Its log odds contribution is **−6.84422**, enough to reverse the previous +6.39486. A measured direction comes from the continuous inverse of a contextual state. Its sign can disagree with the public vector of the correct wordpiece.

The [intervention](rate_reverse.py) locates the sign by binary search over the deterministic acquisition prefix. It is sign 1,009 counting from zero, at byte 311, bit 1 counting from the least significant bit. Reverse that bit, recompute the checksum and decode again. All **1,015** other measurements and the ordered region stream stay identical. The mass of *ester* rises from 0.378468 to 0.999946. The worker receives only one 312-byte record and the questions per read. Both methods use the same soft lift in this intervention.

| Body | Coupled answer | Fixed-body local answer | Piece errors, field / local |
|---|---|---|---:|
| Deployed gain 12 | Devin Hilk | Devin Hilk | 4 / 6 |
| One reversed sign | Devin Hester | Devin Hester | 3 / 5 |

All four reads selected $[85,88)$. The field's other two corrected pieces did not decide this answer. Changing the sign was sufficient through the complete contextual reconstruction and question head. No sampling interval applies to this diagnostic. The four isolated reads took 2.76 seconds in total inside the reader and peaked at 1,401,323,520 bytes RSS. The original costs belong to the [rate ledger](turn-held-13-costs.csv).

Reproduce after both panel audits with `rate_transition.py held 12 13`, `rate_signs.py`, `rate_reverse.py` and `rate_reverse.py --full` from the research environment. The intervention requires the matching original local packets. The rate traversal also accepts two completed rates of the uncased textbook or film comparison. For future experiments use separate development data to test how often observed signs oppose the embedding inverse's most likely public direction. Keep the 16-bit protocol sealed.
