# Does modeling a complete list change what the reader learns?

[Training data](OREGANO-PILOT.md) · [Plan](../OREGANO.md) · [Structured log](../results/oregano_fit_structured.csv) · [Direct log](../results/oregano_fit_direct.csv)

**The complete-answer training loss helped most on the 37 supported list questions used for checkpoint selection.** At the selected first pass, the complete-answer loss was 3.300 for the structured model and 4.669 for the direct reader on these questions. Both use the same seven count scores and four boundary roles. The direct reader did better on questions without any supported answer in the inspected regions. The comparison uses 1,448 checkpoint questions and says nothing yet about returning exact words on the full evaluation panel.

| Mean complete-answer loss, lower is better | Initial | Direct 1 | Direct 2 | Structured 1 | Structured 2 |
|---|---:|---:|---:|---:|---:|
| All 1,448 | 10.789 | 0.447 | 0.552 | 0.381 | 0.436 |
| No supported crop | 10.690 | 0.101 | 0.100 | 0.112 | 0.085 |
| One part | 10.996 | 1.216 | 1.643 | 1.026 | 1.316 |
| Two or more parts | 12.093 | 4.669 | 5.408 | 3.300 | 3.941 |
| Earlier prompt overlap | 10.864 | 1.178 | 1.482 | 0.950 | 1.161 |

Each model had 17,748,875 trainable numbers. Both saw the same 10,946 training questions on each of two passes and took 3,650 updates. Their initial parameters, initial checkpoint logits, per-epoch inputs, order and padding hashes agreed. The structured and direct updates took 2,058.92 and 2,048.17 seconds respectively, excluding validation. Another reader was active during these training runs. These are training measurements only.

Both models reached their best overall complete-answer loss after the first pass. Their second passes reduced the direct role loss but hurt complete recovery as measured by this loss. The direct loss at the selected checkpoint favored direct training, 0.275 against 0.340. A result can change with the chosen objective. The relevant tests use the locked [answer choices](../OREGANO-ANSWER.md) and [word-limited displays](../OREGANO-ZOOM.md) across the entire application panel.
