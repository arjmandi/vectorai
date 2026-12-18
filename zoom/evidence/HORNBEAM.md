# Can we repair a skipped word by interpolating its neighbors' messages?

[Motivation](../HORNBEAM.md) · [Reading procedure](../HORNBEAM-READ.md) · [Decision rule](../HORNBEAM-GRADE.md) · [First-panel choices](../results/hornbeam_selections.csv) · [All 70 alternatives](../results/hornbeam_check_summary.csv) · [All 252 comparisons](../results/hornbeam_pairs.csv)

**One more message did not close the gap.** The primary reader stored a passage state after five layers. At query time, it estimated how much each skipped word would have changed by linearly interpolating the changes of nearby surviving words and adding half of that correction. The word sent one more attention message. The earlier reader already let words transmit as they left.

The diagnostic had 1,024 questions with a supplied source and rival each. Neither the work of finding the passages nor the rest of the 10,000-request service is included here. The first panel chose the depth and size of the correction. We used the same second panel as earlier reader tests, with 10,000 paired article resamples and the strongest eligible rival reselected in every draw.

## What did the reader gain?

| Fraction retained | Depth and correction | F1 | Source % | Registered rival F1 | Change in F1 |
|---|---|---:|---:|---:|---:|
| **25%** | **5, half** | **86.31** | **95.90** | **87.06** | **−0.75 [−1.83, −0.29]** |
| 25% | 9, full | 86.58 | 95.70 | 87.06 | −0.48 [−1.36, −0.18] |
| 37.5% | 5, full | 87.86 | 96.00 | 88.48 | −0.62 [−1.61, −0.18] |
| 37.5% | 7, half | 87.90 | 96.39 | 88.48 | −0.58 [−1.53, −0.21] |

The first row faced 172 alternatives. Its source accuracy trailed by 0.39 points [−1.32, −0.12]. Both point estimates were within one point of that restricted comparison. Only 4,968 of 10,000 draws kept both within one point. The point estimate missed strict parity. Limiting direct costs by active work alone, padded work alone or both yielded the same strongest F1, 87.03. Compared to the adapted full reader at 89.85, the primary trailed by 3.54 [−4.86, −2.22]. Even the best result after inspecting all harmonic choices was 88.07 at the larger fraction.

## Was interpolation the only problem?

No. At the primary depth, simply sending the stored document state gave 86.60. Supplying the true skipped states from a fresh full-prefix calculation gave 86.62. Sending no additional message gave 86.91. The primary's deficit to this last method was 0.60 points [0.009, 1.25]. The fresh diagnostic drove the local state and context error to zero. A perfect repair at **one layer** still leaves the other layers sparse and keeps the same eligible answer positions. It is not a bound on what a retrained reader could do.

Across 209,525 skipped positions, the primary lowered the context root mean square error from 0.1154 for the masked control to 0.0781. The stored document alone reached 0.0718. Interpolation also made the reconstructed states less accurate than the document alone, 0.2279 versus 0.1965. A better local approximation and a better answer are different objectives.

## What did it cost?

| Relative to the full paired reader | Active work | Padded work |
|---|---:|---:|
| Primary reader alone | 33.04% | 43.04% |
| Primary plus one preparation | 69.32% | 79.65% |
| Fresh diagnostic, depth five | 74.71% | 84.71% |
| Late choice at 37.5% plus preparation | 95.37% | 107.96% |

One [store](../results/hornbeam_check_stores.csv) occupied 233,268,480 bytes for 303,735 positions in 2,020 documents. Preparing it took 5.32 seconds at depth five. The diagnostic sweep of all methods and depths took [410.83 seconds](../results/hornbeam_check_reads.csv) with concurrent work. The [operation counts](../results/hornbeam_check_work.csv) distinguish the full and padded shapes. Both panels were recaptured and the grades and paired comparisons reproduced. The [70-policy first panel](../results/hornbeam_tune_summary.csv) is included even where the comparison ranking reversed.

These are floating point work estimates and development times. The bank charge, common preparation and the supply of two specific passages forbid treating the reciprocal of the reader ratio as an end-to-end speedup.
