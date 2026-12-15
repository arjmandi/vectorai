# Can we keep a document's claims consistent as we zoom?

[Overview](../STATUS.md) · [Initial plan](../EDGES.md) · [Calibration and comparisons](../EDGES-PLAN.md) · [Sentence transfer](../EDGES-SENTENCE.md) · [Proof](../THEORY.md#385-when-a-relationship-on-one-page-entails-another)

**We can guarantee that certain linked answers enter a view together.** On the original 500 held-out articles the independent reader violated 128 required links at its chosen cutoff. The field eliminated those violations and kept roughly the same F1. A simpler rule copying confidence to the required companions also removed all violations. Our best basis for preferring the field is its mathematical objective. These results do not give it a decisive accuracy advantage.

## What we stored

Take a document with a supplied set of entities, each represented by its occurrences in the text. A request asks for every object of a named relationship for one subject. For example, someone whose mother is recorded should appear among that person's children under one of the conventions in the data. A fact is an ordered pair of different entities and a property. A word address tells us where that entity is mentioned. It does **not** prove that this sentence verifies the relationship.

The [released ATLOP reader](https://huggingface.co/raphaelmansuy/atlop-roberta-base-redocred/tree/5a0d3c476779865aa87beff337068e2f8e607789) supplies 96 scores per ordered pair. For each pair it multiplies the two entities' attention to each word, averages over heads and uses the resulting weights to pool the contextual token vectors. These quantities and entity representations feed a classifier. Our [independent implementation](../src/edge_reader.py) reproduced all four [published development counts](../results/edge_dev_500_all-star.csv) exactly. It predicted 14,925 claims, 12,528 correct out of 17,284, with 1,832 of its successes matching names and properties in training.

We **added supervision**. We used the 500 development articles to calibrate chances of true claims in five partitions by article title, selected charges using held-back development predictions, then fitted the calibrators on all development articles. A contextual calibrator uses the reader's margins on this pair and its neighborhood, source positions and training counts. A stronger control also receives supplied entity types. We kept [all model and price choices](../EDGES-READY.sha256) before computing test predictions. This is a local record of choices in a follow-up study.

Keep a possible fact if its margin exceeds −7 or it follows from one that did. For every directed relationship observed at least 25 times, retain the companion rules that were satisfied on **all** its training instances. There were 28 under the original convention and 49 under the expanded one. Give each candidate a chance $a_i$. For a rule from $i$ to $j$ require $u_i\le u_j$. The field moves toward $a$ while respecting all these inequalities. Its equilibrium is the least-squares constrained solution $u$. Reveal exactly the claims with $u_i>p$.

**Why this matters.** One set of numbers supports every price. A shown claim cannot lose a required companion, and no shown claim disappears as the price decreases. At every price this particular selection maximizes total estimated benefit less the price paid per fact under the rules. A [direct optimizer](../native/edge_hull.cpp) also solves that problem. Both agreed across [original](../results/edge_original_verified.csv) and [expanded](../results/edge_expanded_verified.csv) for 2,713,365 instances of a connected component and a charge. An implication learned from data can still be wrong.

## Three views of the same memory

The 500 [Re-DocRED](https://aclanthology.org/2022.emnlp-main.580/) test articles have 9,779 clusters and 198,670 directed pairs. We computed 19,072,320 raw margins once. Only 96,061 candidate locations survived on this edition. The field can be read at any price after that pass. The three prices were chosen on development. The shortest targets at least 95% precision on development. The middle maximizes development F1. The last halves the middle price.

| View | Facts | Precision | Recall | F1 | Complete answers on positive requests | False replies per 1,000 empty requests |
|---|---:|---:|---:|---:|---:|---:|
| Short | 9,204 | **95.77%** | 50.52% | 66.15 | 43.63% | 0.26 |
| Selected | 16,219 | 81.84% | 76.07% | **78.85** | 65.75% | 1.87 |
| Review | 20,950 | 70.27% | **84.38%** | 76.68 | **68.27%** | 3.76 |

The larger display added true claims **and** false ones. There were 938,784 possible requests, of which 12,607 had any recorded answer. The middle view got 8,289 of these completely right, including 1,741 of 3,204 with multiple objects. It also answered 1,729 of the 926,177 requests with no recorded answer. Of the 2,946 incorrect claims, 481 had a correct ordered pair under a different property. A policy that withheld everything would have 98.66% accuracy averaged over all requests and recover no positives. This is why the positive grade is indispensable.

## What produced the gain?

| Control | Original test F1 | Field minus control, points | Expanded test F1 | Field minus control, points |
|---|---:|---:|---:|---:|
| Released margin cutoff | 77.80 | **+1.05 [0.55, 1.54]** | 68.09 | **+12.33 [11.37, 13.32]** |
| Single recalibrated cutoff | 78.17 | **+0.68 [0.25, 1.10]** | 68.63 | **+11.79 [10.85, 12.75]** |
| Same contextual chances, independent | 78.81 | +0.04 [−0.10, 0.17] | 80.44 | −0.02 [−0.17, 0.14] |
| Propagate contextual confidence upward | 78.81 | +0.04 [−0.16, 0.23] | 80.52 | −0.10 [−0.29, 0.08] |
| Strongest eligible alternative chosen on development | **79.04** | −0.19 [−0.49, 0.08] | **80.52** | −0.10 [−0.29, 0.08] |
| Contextual field | **78.85** | Reference | **80.42** | Reference |

[Original intervals](../results/edge_original_effects.csv) · [Expanded intervals](../results/edge_expanded_effects.csv) · [All original grades](../results/edge_original_test.csv) · [All expanded grades](../results/edge_expanded_test.csv)

Ten paired two-sided intervals share a Bonferroni adjustment and 10,000 article resamples. The selected alternative on the original had types and upward propagation. On the expanded release that choice coincided with the simpler contextual propagation, so two rows are identical there. An inability to detect a difference between two choices does not establish exact equivalence.

The independent contextual reader violated 128 of 2,531 active implications on the original and 315 of 11,094 on the expanded release. Across **all** possible charges the independent rates misordered 8,960 and 21,569 links respectively. Both versions of the field and the two simpler closures had zero such violations. On identical inputs the field lowered the total squared error of the predicted probabilities, including omissions, from 5,382.12 to 5,373.46 and 6,391.23 to 6,377.81. Its [best hindsight F1](../results/edge_original_diagnostic.csv) on the original was 78.92. Changing the price alone has little room left.

## Why the twelve-point jump needs context

The [Re² revision](https://aclanthology.org/2026.eacl-long.213/) uses the same documents. We used the [rule-expanded Re files](https://github.com/klassessg/re2-docred/tree/006412ef599a3fd6039b3746cc2d1e22fc600d62/dataset), excluding other test variants. The [source audit](../results/edge_sources.csv) confirmed that every token and supplied mention is identical across editions. The test set gained 4,796 unique labels and lost none. We counted each unique triple once, collapsing 48 duplicates on test. On training we found 110,557 unique labels in 110,742 rows, compared with 110,202 reported in the paper. We used the pinned files throughout.

Merely propagating the raw reader's chances under those rules already scored **79.87** on the expanded task. The [original field graded on the expanded labels](../results/edge_original_sensitivity.csv) fell to 69.45. The [expanded field on the original labels](../results/edge_expanded_sensitivity.csv) scored 69.97. Much of the apparent improvement is learning which convention to use. It is not evidence that the reader acquired twelve points of new information from these articles.

Even with perfect input labels, the original training rules require one change on test. One true *part of* claim lacked its *has part* counterpart. Forcing all rules requires at least one error. The [exact bound](../results/edge_bounds.csv) shows that adding the one missing claim attains the best possible constrained F1. More serious, **690** original positive facts had no candidate location. No later threshold can find them.

## What happened to the fast sentence writer?

The [interactive writer](../output/Vectorai-Quotations.html) had 21 properties in common with this inventory. We submitted every subject and every sentence containing that subject. A proposed value had to match a supplied object mention at the exact location. The stronger alternative scored every aligned mention directly. All grades below use the original release, with 205,359 requests, 4,987 positive slots and 5,949 true claims. No entire test sentence matched its small writer's training examples under the [normalization used](../results/edge_sentence_test_inputs.csv).

| Reader | F1 | Complete positive requests | False replies per 1,000 empty requests |
|---|---:|---:|---:|
| Original sentence field and fee | 8.22 | 15.74% | 83.32 |
| Sentence field, cutoff tuned on development | 10.38 | 9.77% | 24.95 |
| Field on every aligned object, tuned | 10.43 | 9.65% | 23.93 |
| Local control on aligned objects, tuned | 9.04 | 10.13% | 35.43 |
| Document reader, tuned on the same 21 properties | **82.53** | **73.39%** | **2.31** |

The initial writer emitted 30,187 fragments. 11,198 did not link to an object. Even the more permissive mention selector could reach only 2,881 of 5,949 facts, a perfect-precision F1 ceiling of 65.25%. Many entities never appear together. The model also made many more guesses on unrelated properties than the sentence benchmark suggested. The source contracts, training and size of the two readers differ. The [transfer results](../results/edge_sentence_test.csv) measure the failure of the small reader as a substitute for this document task.

## What can be claimed relative to published work?

We reproduced the released development counts, then reran that document reader locally, and scored its predictions under both conventions. The [checkpoint card](https://huggingface.co/raphaelmansuy/atlop-roberta-base-redocred) reports 79.08 F1 on original test using an additional decision model whose answer cache is unavailable. The [ACL 2026 ATGL paper, Tables 2 and 9](https://aclanthology.org/2026.acl-long.1603.pdf#page=6) reports 82.13 F1 and 81.25 Ign F1 with TTM-RE and RoBERTa-large. Our field scored **78.85 and 77.75** on the original release. Those stronger readers used other training and were not rerun here. The field has not set a record.

For six policies per release, the [upstream evaluator](https://github.com/tonytan48/Re-DocRED/blob/ccfb54f5ddf5836027c87badda10f6dfc56efaac/evaluation.py) and [our implementation](../src/edge_measure.py) agreed on F1, Ign F1, precision, recall and the three long-tail quantities to [within $2×10^{-16}$](../results/edge_official.csv). The first comparison took the frequent-group precision and recall in place of the long-tail pair. We [corrected the indices](../EDGES-SCORE.sha256) and ran the check again without changing predictions or scores. The public evaluator received an empty distant-training file. We report only the annotated-training version of Ign F1. We preserved all supplied aliases for this comparison even when an alias differed from the words at its address. There were 317 such mismatches on test.

**Decision.** Make the document the unit of writing, keep a separate record of which rules define the task, and let every answer point back to evidence. Retain the simple propagation control. These tests give no end-to-end speed claim, no automatic inference of entity identity and no guarantee that the evidence for a claim is sufficient.
