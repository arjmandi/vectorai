# Can a numerical repair transfer to a different task?

**Yes for numerical agreement. The adaptive reader still loses relevant results.** Keeping the same six constants we chose for novels, the packed scorer recovered 7,027 of 7,030 top-five addresses under a different encoder. The adaptive search recovered 6,791. After removing verbatim copies of the input, the adaptive reader found **13 fewer marked counterarguments** than the direct computation.

[Plan](../ARGUMENT.md) · [Why the constants help](GAUGE.md) · [Derivation](../THEORY.md#436-a-change-of-coordinates-that-preserves-every-source-address) · [Outcomes](../results/argument_outcomes.csv) · [Uncertainty](../results/argument_pairs.csv)

## A useful trap in this benchmark

[ArguAna in BEIR](https://huggingface.co/datasets/BeIR/arguana) pairs an argument with a counterargument. Every one of the 1,406 queries occurs verbatim among 8,674 candidate bodies. In 108 cases the copy has a different identifier. Removing only identical identifiers misses them. There are only 1,298 unique query bodies, so treating every request as independent exaggerates the sample size. Five of the [positive identifiers](https://huggingface.co/datasets/BeIR/arguana-qrels) are absent from this corpus.

All five readers located every verbatim copy in their first five and returned it **first** in 1,404 cases. All agreed on first place for every request. Agreement at rank one would tell us almost nothing about finding a counterargument.

We scored the entire corpus using [ColBERTv2](https://huggingface.co/lightonai/colbertv2.0) at its released lengths. The model clipped every question and 1,424 documents. It produced 44,992 query directions and 1,491,997 document positions in 128 dimensions. None had six absolute coordinates above 0.375. Appending a shared 16-coordinate block containing six copies of that value and ten zeros fixes the candidate scale in this implementation while preserving mathematical rankings.

## Full corpus, then remove the copy by exact body

Overlap is the percentage of the direct reference's five addresses recovered on average. Ordered is the fraction of complete lists that match in order. The other columns score the first four **after** deleting the verbatim copy. A hit is the presence of the sole marked counterargument. MRR gives credit divided by its rank, with zero for a miss.

| Search | Overlap at 5 | Ordered | Overlap at 4 | Hits at 4 | Hit rate | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Direct floating point | 100% | 100% | 100% | 724 | 51.49% | .3541 |
| Packed full | 95.41% | 56.12% | 94.26% | 721 | 51.28% | .3559 |
| **Packed full with six** | **99.96%** | **99.43%** | **99.95%** | **724** | **51.49%** | **.3542** |
| Adaptive | 92.86% | 49.64% | 91.07% | 712 | 50.64% | .3540 |
| **Adaptive with six** | **96.60%** | **86.70%** | **95.75%** | **711** | **50.57%** | **.3511** |

The repaired full search changed membership on just three requests. It gained one hit and lost one, both within the same resampling component. A zero interval on that difference therefore cannot certify identical behavior. Excluding only the five unavailable targets changes the direct hit rate to 51.68% and the repaired adaptive rate to 50.75%.

## What can be attributed to each stage?

* **Numerical correction.** Across 175 groups connected by debate or identical questions, 20,000 paired resamples give an overlap gain of 4.55 percentage points [3.99, 5.12] for full search and 3.74 [3.23, 4.24] for adaptive search, adjusted for both contrasts. Giving groups equal weight changes the estimates to 4.48 and 3.70. Both repaired readers cleared 95% against direct scoring.
* **Early elimination.** Against its own packed reference, the adaptive reader scored 96.50% overlap before the change and 96.61% after. With the arithmetic discrepancy much smaller, the adaptive search still gained six hits and lost 19 compared with direct, a net change of −0.92 points [−1.78, −0.14] adjusted over four comparisons. The full search and adaptive search used the same augmented arrays. We have no evidence here of a gain in judged relevance from adding the constants.
* **Operating cost.** The library reported 14.28% coverage after the change. The two retained document payloads together grew from 1.94 to 2.18 GB. Augmenting both input arrays took 1.76 seconds. Median measured scoring times were 54.14 ms for direct, 412.68 and 451.70 ms for the two full searches and 19.75 and 20.94 ms for the adaptive ones. These were consecutive passes with other workloads active and exclude encoding. They do not establish an end-to-end speedup.

This compares a pinned [released package](https://pypi.org/project/colbandit/0.1.0/) with an external baseline on a benchmark from [Table 4 of Col-Bandit](https://arxiv.org/html/2602.02827v2#A1.T4). Differences in inputs, hardware and reference scoring prevent a direct replication claim. The five-result experiment locates two independent risks for Vectorai. A low-precision comparison can lose an exact match, and skipping a candidate after fixing that arithmetic can still remove the only marked answer.

[Encoding](../results/argument_encoding.csv) · [Geometry](../results/argument_geometry.csv) · [Timing and sample checks](../results/argument_work.csv) · [Storage](../results/argument_charges.csv) · [Machine](../results/argument_hardware.csv) · [Input format correction](../results/argument_migration.csv)
