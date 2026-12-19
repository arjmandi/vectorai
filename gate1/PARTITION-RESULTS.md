# The transfer task has almost no headroom at the chosen rate

**Exploratory static control.** The most consequential follow-up to the [first Gate 1 result](REPORT.md) was a better rival. The 3,073-byte transfer record can hold every transfer fact with enough precision for the existing decoder. It then gets **998 of 1,000 answers with the exact evidence**, equal to the full-precision reader. Both exceptions are retained. Even granting a challenger 1,000 correct answers, the prescribed paired lower limit against this control cannot be positive on this sample.

[Allocation plan](PARTITION.md) · [Local variant](PARTITION-LOCAL.md) · [Scores](results/partition-scores.csv) · [Paired comparisons](results/partition-comparisons.csv) · [Record sizes](results/partition-bytes.csv) · [Attainable gain](results/partition-ceiling.csv)

## How the control works

On English bAbI 5, the task family is known. Every measured question concerns a transfer. The writer has the projected real-valued sentence states. It uses the frozen attribute reader to detect transfer events. It has no question, answer key or supporting indices. It builds 36 centroids for the observed combinations of actor, recipient and object, and encodes the remaining clauses at lower precision. The ordinary task interpreter sees the decoded hidden trajectory. This test asks how far a specialized static compressor can go with the target already defined.

| Item inside the self-contained record | Bytes |
|---|---:|
| Header and integrity check | 32 |
| Transfer mask for 5,290 clauses | 662 |
| 36 transfer centers, four-bit components and half-precision scales | 504 |
| Transfer indices, packed in radix 36 | 558 |
| Four centers for other clauses, half precision | 192 |
| Remaining indices | 1,110 |
| Zero padding | 15 |
| **Total** | **3,073** |

[Machine-readable accounting](results/partition-local.json). This record shares only the original attribute and question interpreter with the DE reader. No external dictionary is needed. It has explicit position-indexed codes, so it is a static competitor. Nothing in this result counts as a DE achievement.

## Why average error and meaning disagree

| Transfer model | State error | Correct facts out of 5,290 | Answers out of 1,000 | Answers with exact support |
|---|---:|---:|---:|---:|
| First coupled model | 94.16% | 308 | 288 | 4 |
| Shared 22-center quantizer | 54.69% | 1,912 | 161 | 101 |
| Shared transfer-priority code | 58.41% | 1,666 | 998 | 998 |
| Self-contained transfer-priority code | 69.41% | 1,364 | 998 | 998 |

Moving from 54.69% to 69.41% error loses 548 reconstructed facts and **gains 837 answers**. This is possible because the facts being lost rarely matter to this benchmark. The self-contained code beats the previous best answer rate by 65.9 points, with an exploratory 95% paired interval of [62.1, 69.0]. An application with unknown future questions needs a broader test. Preserving a few known attributes cannot establish a representation of general meaning.

A separate [50,014-byte public bank](results/partition-shared.json) of training-only centroids was shared by all texts in the shared variants. Packing groups of 64 symbols at radix 22 or 24, instead of restricting every code to a whole number of bits, helped make more centers feasible. The task-conditioned bank also changed the training distribution. These effects are not separated. This control reached **72.7%** on negation and **35.7%** on composition, with 61.6% and 18.7% strict support respectively. On the 260 explicitly negative supports it got just 70 correct. Total accuracy can improve while this critical subset suffers. The first equation got 190 of those 260 while favoring “no” heavily.

## Why strict superiority cannot be shown here

The incumbent misses two questions in two of the 200 story groups. Draw 200 stories with replacement. The probability of omitting both error groups is

$$ (198/200)^{200} = 0.13398. $$

On these draws, **every** challenger has a gain less than or equal to zero. This also holds if a still stronger rival is chosen within the draw. The mass exceeds both the ordinary 2.5% lower-tail level and its seven-test Bonferroni counterpart. In the actual 10,000 resamples, 1,351 omitted both groups. The lower limit for a perfect challenger is exactly zero in both tests. This is a property of the decision rule on these 1,000 queries, with no inference about the population of all possible questions.

Preserve the original outcome. Keep this transfer task as a fidelity check. Use a separate stress test with previously unqueried facts, counterfactual changes and enough difficult cases to distinguish methods at a common rate. A positive result there would be a separate claim.

## Audit note

The first attempted isolated read stopped before evaluation when Python lazily requested its ZIP filename codec. [The replay entry point](partition_run.py) preloads that standard-library codec before the input restriction. No weights, data, scoring or decision rules changed.
