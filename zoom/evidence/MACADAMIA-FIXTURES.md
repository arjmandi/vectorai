# Can we check all three service formats before timing them?

[Clock](../MACADAMIA-TIME.md) · [Audit](../MACADAMIA-TIME-AUDIT.md) · [Quality tests](../MACADAMIA-TIME-GRADE.md) · [28 receipts](../results/macadamia_fixtures_time_audit.csv)

**The independent verifier recovered 786 replies containing 16,582 characters.** Each reply was located in the original passage, and each reading decision was checked against the execution trace. Across these fixtures it accounted for 1,501 full reads, 250,807 active reader positions, 366,624 padded positions and 260 proposals. These totals check the accounting. They combine different pilot sets and cannot measure speed or accuracy.

| Stored pilot | Programs | Questions per program | Replies |
|---|---:|---:|---:|
| [Fixed actions and mixtures](MACADAMIA-PILOT.md) | 17 | 17 | 289 |
| [Earlier queue, first repetition](QUEUE-LIVE.md) | 10 | 48 | 480 |
| [New allocation](CASHEW.md) | 1 | 17 | 17 |
| Total | 28 | | 786 |

The records use different conventions for a score never purchased by the reader. Before running the earlier verifier, we check the unused positions against the trace, then translate their missing-value representation. A valid number cannot be substituted for an observed score by this conversion. The original hashes and the reconstructed replies are checked on both export and verification.

The new clock adds three allowances for the same adaptive reader, bringing the total to 31 services. Each must build its own collection, retrieve the candidates, return the actual words and verify them before the clock stops. The [grade](../MACADAMIA-TIME-GRADE.md) requires both trials to clear the quality requirements against the archived and newly measured reference. The familiar 2,048 questions can expose a bottleneck. A claim about 10,000 fresh requests requires its own test.
