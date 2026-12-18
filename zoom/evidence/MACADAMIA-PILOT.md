# Can we serve all of the fixed programs directly?

[Algorithms](MACADAMIA.md) · [Deployment](../MACADAMIA-READ.md) · [Next comparison](../MACADAMIA-TIME.md) · [Receipts](../results/macadamia_pilot_checks.csv)

**All 17 implementations reproduced the earlier choices on the pilot.** Every paid document, source ranking, output source, quoted word and character address agreed for all 17 questions under every policy. A second fresh process reproduced every trace. The pilot has separate questions and source passages from the 2,048-question comparison. This result verifies these inputs only.

## Which records are needed?

The [smaller record](../results/macadamia_pilot_records.csv) took 58,608,933 bytes to store 2,177 passages. The full record took 311,120,677 bytes, including 252,511,744 additional bytes of model states. The two implementations of each policy requiring those states can either store all of them at index construction or build just the necessary ones from the original passages during service. Both acquire the question's representation during retrieval. Neither can load a previous answer.

| Direct program | Full reads | Contexts rebuilt on demand | Compact answers returned |
|---|---:|---:|---:|
| Compact only, 31846 | 0 | 17 | 17 |
| Conditional return, 55188 | 17 | 2 | 1 |
| Conditional return, 114497 | 17 | 17 | 1 |
| Strict mixture | 30 | 4 | 0 |
| One-point mixture | 25 | 0 | 0 |
| Equal-work mixture | 13 | 4 | 4 |

The earlier [omission proof](../THEORY.md#1013-when-a-fixed-control-can-skip-the-compact-reader) allows 55188 to skip the second forecast when the full read uses the compact reader's leading passage. On this pilot that removes 15 of 17 forecasts. The one-point mixture required none under the fixed assignment. An adaptive implementation must measure the actual work it incurs. The smaller number of forecasts is insufficient on its own for a speed claim.

Across the six [matched storage comparisons](../results/macadamia_pilot_variants.csv), 12 confidence values changed, by at most 0.000165, with no change in a compact word position or decision. The remaining five fixed programs use just the smaller index, without reconstruction. All [differences from the archived actions](../results/macadamia_pilot_drift.csv) were assessed after delivery. This engineering pilot shared the two [index builds](../results/macadamia_pilot_records.csv) across [services](../results/macadamia_pilot_cost.csv). The controlled timing comparison will charge a new build to every service.
