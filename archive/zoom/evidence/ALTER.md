# Can we distinguish a changed question from a changed citation?

[Stress-test plan](../ALTER.md) · [Grading](../ALTER-SCORE.md) · [Question repair](INTENT.md) · [Version audit](../REDLINE.md) · [Proof and counterexample](../THEORY.md#374-which-conclusions-survive-a-change-of-edition)

A change can break three things independently. The reader might misinterpret the question, overlook the answer, or give the old location of the right sentence. We found all three. **The largest measured effect was a change of question.** A second finding is that evaluating the right quotation against a stale address can charge the reader for a mistake it did not make.

## What was held constant

We took [Ho et al.'s paired questions and context edits](https://github.com/Alab-NII/multi-hop-analysis/tree/5831c482efc72e6c543946a2ff8956eddc3a29ed) for 2WikiMultiHopQA. Only the current question and the displayed articles enter the reader. Each test uses the same 12,576 public cases. The context variants repeat each of four transformations five times apiece. There are 251,520 question-version pairs, **12,576 original examples**.

The original 64-channel flow, equally wide local model, four article decisions and single- and multi-value outputs were already available. The [operating reader](../ALTER-SCORE.md) permits a matching training observation on single-valued roles and does not skip computing the other candidates. The comparison uses this same readout in each edition. Earlier results with the complete joint scoring rule allow entity aliases. The stress-test authors' evaluation uses the **literal normalized answer without aliases**. [The independent run](../results/alter_verified.csv) agreed within published rounding on all 768 official values. [Download identities](../results/alter_input.csv) · [Run record](../results/alter_run.csv).

| Intervention | Answer exact % | F1 | Change in points | Adjusted interval | Advantage over local, points |
|---|---:|---:|---:|---:|---:|
| Original | 86.55 | 90.06 | — | — | +0.60 |
| New question, same articles | 36.49 | 39.34 | −50.06 | −57.35 to −41.47 | −0.03 |
| Add one unrelated sentence | 79.59 | 84.63 | −6.97 | −7.99 to −6.11 | +1.55 |
| Add one related sentence | 79.62 | 84.75 | −6.94 | −7.94 to −5.98 | +1.73 |
| Add both | 79.33 | 84.38 | −7.22 | −8.28 to −6.34 | +2.03 |
| Reverse their order | 79.27 | 84.31 | −7.28 | −8.34 to −6.40 | +1.61 |

[Output means](../results/alter_means.csv) · [Paired uncertainty](../results/alter_effects.csv). These are **percentage-point** changes. The five primary comparisons resample connected groups of shared source titles 5,000 times with all versions kept together. Intervals use a five-comparison correction. Mean [relative reductions](../results/alter_delta.csv) in answer exact match were 8.05%, 8.02%, 8.34% and 8.41% for the context edits. [Ho et al., Tables 3 and 4](https://aclanthology.org/2023.findings-eacl.87.pdf#page=7) include systems with smaller relative losses. Robustness and absolute accuracy can rank systems differently.

## Why changing a question hurt so much

The question string changed in 12,574 cases. The supplied answer string changed in 11,762, but **all old answer identifiers remained**. Applying the old alias table inflated answer exact match on the new question to 40.12%. The older proof labels cannot be taken as full reference answers for the subquestions either. Only the answer grades are used for that comparison.

The reader correctly answered 84.55% of questions derived from bridge comparisons, 71.74% from simple comparisons, **1.24%** from compositional requests and **1.10%** from inference requests. The last two often require one step of the old chain. The correction is to bind the new operation before deciding what evidence to buy. [The new reader](INTENT.md) reached 90.35% fresh on the same public edited questions after studying the failure.

## How much of the support loss is an address issue?

The [first audit](../results/alter_audit.csv) compared whitespace-insensitive sentence text at the marked coordinates. At 70 original questions at least one target was ambiguous or absent. On every one-sentence insertion panel the counts were 10,690 unchanged, 1,589 different and 297 unavailable. With two extra sentences the corresponding numbers were 10,690, 1,341 and 545.

Next we used the **exact prior articles** for evaluation. This is separate from the fresh reader. We checked every title after the same coalescing of duplicates as in the actual reader. Each of the 2,504,740 title occurrences was retained as the exact final sequence of lines of its new article. In 1,006,080 title occurrences the sequence started later. For a known old address we can therefore add the number of inserted lines and verify the literal quote again. [Source coverage](../results/redline_pairs.csv) · [Per-version results](../results/redline_audit.csv).

| Same fresh flow predictions on 250,120 comparable pairs | Supplied support EM | Support EM at mapped original sentences |
|---|---:|---:|
| One unrelated sentence | 75.73% | 88.86% |
| One related sentence | 75.71% | 88.92% |
| Both | 74.99% | 88.20% |
| Both, reversed | 75.19% | 88.36% |
| **Pooled** | **75.40%** | **88.58%** |

[Counts](../results/redline_totals.csv). For each of 20 versions, 12,506 original targets could be checked. The comparison holds the prediction, denominator and evaluator fixed. The mapped support set differed from the supplied set 36,320 times. A previous failure became a success 33,111 times and a success became a failure 148 times. These supplementary scores locate the old marked text. They are **not official results** and do not test whether a new fact should overrule an older one. The pooled 79.45% answer accuracy on all 251,520 pairs remains unchanged.

For the previously issued flow proofs, 579,040 of 621,600 quoted intervals moved. **Every quote survived** in the new versions. The first implementation incorrectly expected the authors' case-insensitive score to be invariant under all such shifts. Two titles differing only in capitalization can be shifted by different amounts. We [retained the original assertion](../history/redline_audit.py.txt), [added a failing example](../tests/test_redline.py) and [checked literal equality separately](../experiments/redline_audit.py). There were 50 changed case-folded scores and zero violations of the literal identity. An earlier editor's name survives just as readily if a new header says that the attribution was in error. A safe historical map and a current answer are different promises.
