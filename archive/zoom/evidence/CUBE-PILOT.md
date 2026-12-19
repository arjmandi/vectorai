# Can we account for each proposed reading?

**16 December 2026.** [Intervention](../CUBE.md) · [What the chooser can see](../CUBE-COST.md) · [Training split](../CUBE-READ.md) · [Numerical verification](../CUBE-PRECISION.md)

We issued [32 actual prompts](../results/cube_pilot_responses.csv) on two questions from a single development work, separate from the 19 evaluation works. The first request opened an independently chosen subset of the four supplied addresses. All other subsets received separate calls from scratch. The independent re-tokenization, hashes, ordering, zero cache reuse, grade fractions and response accounting passed. Generating the 32 replies took a combined 95.85 seconds excluding setup. The reader reported 3.229 GB peak memory. This counts MLX's reported peak so far, not every process on the computer.

The pilot ran through the whole pipeline including the second-call access check, 119 possible purchase policies, the [exact gradient reconstruction](../results/probes_pilot_summary.csv) and [bit-level stopping tests](../results/cube_pilot_transfer.csv). We used the other question from the same work to check the code for an out-of-fold prediction. Neither the two answers nor intervals computed by resampling their single work provide a useful estimate of performance. The controls and training settings stay as specified in advance.

## Reproducibility correction

The first diagnostic console line divided the memory report by a billion a second time. MLX already reports decimal GB. The per-request and per-level ledgers had preserved the original number. We corrected the single console line after the pilot and before the test calls. The earlier grader had SHA-256 `e8964f27e2d6e71a3dea670429fdb6870ab7d48cfa02d53b42e741f363b5e264`. The [updated code ledger](../CUBE-CODE.sha256) records the current file. Regrading gave identical SHA-256 values for [all eight pilot tables](../CUBE-PILOT-REPLIES.sha256). No scoring, reader, allocation or selection behavior changed.

The [reproduction guide](../REPRODUCE.md) separates fitting from replaying these decision and precision experiments. Only the former needs local questions, answers and generated strings.
