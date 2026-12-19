# Can we tell when the sentence leaves out the answer?

[Status](../STATUS.md) · [Task and split](../ABSENCE.md) · [Mathematics](../ABSENCE-FIELD.md) · [Decisions](../ABSENCE-DECIDE.md) · [Depth and cost](EXITS.md) · [Reproduce](../REPRODUCE.md#ca-which-questions-have-no-answer-in-this-sentence)

An earlier writer supplied a property for every article, even when the answer was absent. The new reader can put all its weight on an empty answer. On **5,479** negative requests for properties it saw in training, the number of incorrect positive responses fell from **5,473 to 507**. This improvement combines a new task, examples with no answers and a new objective. Training the same maps with simpler supervision also works.

The more difficult question is what happens when we ask about a **relationship** the model has never been fitted on. There the jointly trained reader scored **66.06 F1**. It relied on reading the question with the sentence. Removing this dependency was expensive in quality.

## The link between information and the equation

A sentence supplies a sequence of numbers. At each position a network provides two scores for the requested property. A path through the field may start or complete a quotation. A path which never starts one is always possible. Multiplying the evidence along a path and adding over paths gives a distribution over every disjoint collection of source spans, including the empty collection. The stored source still supplies the letters. The state evolution is the equivalent of two triangular linear updates per position. The discrete forward algorithm computes it exactly. A second calculation replaces addition of alternative paths with a maximum, then traces back the selected words. See the [two-state derivation](../THEORY.md#328-a-two-state-equation-that-includes-the-absence-of-an-answer) and [implementation](../src/absence_field.py).

This is useful for two separate reasons. A refusal competes with explicit locations during training. A cheap intermediate representation of a sentence can also carry context in both directions. Neither result requires an image or a dense grid. We measure the value of the learned transformations separately from the value of the probability model.

## Unseen relationships

[Levy et al.](https://aclanthology.org/K17-1034/) supply a sentence and a question containing a subject. Each of ten separately trained readers faced 24 withheld properties, 6,000 positive and 6,000 negative cases. In each fold we fit on 32,256 requests, reserved 10,752 further training cases for calibration and selected thresholds on 600 different development cases. The three relation inventories do not overlap within a fold. The method cannot consult the relation name. A new task family is being tested here. A publicly pretrained model might have encountered the subject or text elsewhere.

The [official evaluator](https://nlp.cs.washington.edu/zeroshot/evaluate.py) requires exactly the normalized **set** of words in all gold values. It gives no partial positive credit. For $C$ correct nonempty answers, $A$ returned answers and $P$ positives, the score is $2C/(A+P)$. We calculate this within each fold before averaging. A stricter diagnostic requires the words in order. Withholding on negatives is scored separately. All figures below are percentages.

| Reading strategy | F1 | Precision | Recall | Rejected negatives | Correct in order, all |
|---|---:|---:|---:|---:|---:|
| Reuse article, local maps | 36.92 | 35.91 | 38.34 | 62.96 | 50.46 |
| Reuse article, flow | 38.50 | 39.43 | 37.91 | 70.20 | 53.86 |
| Coefficients available to article model | 40.31 | 40.34 | 40.57 | 68.60 | 54.58 |
| Frozen [MiniLM](https://huggingface.co/deepset/minilm-uncased-squad2) | 58.90 | 55.02 | 63.84 | 69.68 | 66.05 |
| Frozen [RoBERTa](https://huggingface.co/deepset/roberta-base-squad2) | 60.87 | 59.43 | 62.68 | 77.24 | 69.43 |
| Tuned MiniLM, independent endpoints | 66.05 | 63.76 | 68.72 | 80.69 | 74.52 |
| **Tuned MiniLM, collection of spans** | **66.06** | **64.68** | **67.79** | **80.65** | **73.99** |
| Same model, one span only | 66.69 | 65.29 | 68.44 | 80.65 | 74.39 |
| Same model, default threshold | 64.64 | 71.82 | 58.94 | 89.75 | 74.15 |

The primary set reader gave **40,673** correct positive answers, **11,610** false positives on negatives and **8,493** abstentions on positives. It misquoted another 10,834 positive cases. Eight of the 120,000 joint inputs needed truncation and none lost their entire source. All were retained. Negative examples are constructed automatically and some labels can be wrong.

The independent endpoints tied the main reader. The difference was +0.013 points, with an adjusted interval of −0.72 to +0.73. Even just returning the main model's best single quotation found 389 more positives overall. But on the 1,434 multiple-value cases this lowered F1 from 17.64 to 3.64. The advantage in that small group is evidence of a reason to keep the ability to quote several spans. It also shows how much harder the complete answer remains.

For the reusable version a fixed source writer emits a 32-component representation at each position. The question chooses coefficients via a frozen embedding of its template. The flow beat matched local processing by 1.58 points [0.10, 2.89]. Supplying the coefficients to the article encoder itself gained 1.81 more [0.50, 3.28] with an additional learned projection. The large gap to MiniLM also changes the base encoder, architecture and training. It cannot all be charged to reuse. A compact, question-independent representation with competitive open accuracy remains an unsolved problem.

[All metrics](../results/absence_open_macro.csv) · [Per-fold and per-relation breakdown](../results/absence_open_grade.csv) · [Input counts](../results/absence_inputs.csv) · [Paired uncertainty](../results/absence_open_effects.csv)

## Published comparison and replication limits

[Najafi and Fyshe, EACL 2023, Table 6](https://aclanthology.org/2023.eacl-main.224.pdf#page=7) report 58.9 F1 after training with supplied questions, and 56.2 with generated questions. The first is closer to our input. We read their [archived notebook outputs](https://github.com/fyshelab/QA-ZRE/blob/251fd8346bf1ce5f3dee3e8139c5a4cc699efa1c/tail-gen-eval.ipynb) without executing them. Their ten figures average 58.891. The set reader's mean difference was **+7.17 points**. The gaps were positive in every fold, between 2.75 and 12.18 points. Our single-span control also scored higher on every fold.

These are two different fits of different systems. The upstream repository supplies a sample, without the ten corresponding test files. The paper describes a different development count from the public archive we downloaded. We could verify the published numbers, convention and local answers against the official evaluator. We cannot confirm byte-for-byte identical test files, reproduce the other team's inference costs or declare a general record. [All ten comparisons](../results/absence_landmark.csv) and [checks on 12 readers in each fold](../results/absence_audit.csv) show a worst absolute local scoring discrepancy below $3×10^{-16}$.

## Would duplicates explain the result?

There are 52,009 distinct request strings across all ten test folds. Each property appears twice, under separately fitted models. We therefore give every appearance of a property a single shared weight in 5,000 paired resamples. Intervals above adjust for [six primary comparisons](../ABSENCE-DECIDE.md). They describe the variation across the evaluated properties with those fits. They cannot capture every uncertainty in training or the data source.

| Sensitivity | Unit | F1 |
|---|---|---:|
| Official | Mean of ten complete folds | 66.06 |
| First within each fold | 104,022 occurrences after deduplication | 67.49 |
| One weight per raw input | Ratio of expected counts for 52,009 requests | 67.49 |
| First observation in the union | 52,009 requests, whichever fold came first | 67.90 |
| No matching subject or sentence in that fold's fitting or selection data | 97,629 occurrences | 67.84 |

Some requests have conflicting answers. Across all folds 23 input strings have incompatible reference word sets. Even a reader told the best **single** reply per distinct input must make [at least 58 errors](../results/absence_ceiling.csv). Those contradictions are too rare to explain the observed gap. The [identity audit](../ABSENCE-IDENTITY.md), [counts](../results/absence_identity.csv), [weighted grades](../results/absence_distinct_grade.csv) and [overlap checks](../results/absence_overlap_grade.csv) keep this distinction visible.

## Familiar properties

The second task supplies a specific property, subject and sentence. Here we may fit on other cases of that property. We used 25 matching relations and disallowed a shared normalized subject or sentence between this fit and its test set. This leaves 11,390 distinct requests, including 5,911 positives. Six cases originally had conflicting lists. We kept the first in file order. The legacy 2Wiki model predates the exclusions.

| Writer | F1 | Matched positives | Incorrect returns on negatives |
|---|---:|---:|---:|
| Original 2Wiki proposal | 51.93 | 4,491 | 5,473 |
| Same proposal, calibrated refusal | 64.53 | 3,779 | 1,645 |
| Local, set training | 79.39 | 4,801 | 661 |
| **Flow, set training** | **82.16** | **4,888** | **507** |
| Flow, endpoints | 82.56 | 4,982 | 511 |
| Flow, at most one | 83.20 | 5,043 | 556 |
| Flow, set training but return one | 83.35 | 4,959 | 507 |

The primary reader beats its local control by **2.77** points [1.81, 3.74] and the unmodified original by 30.22 points [28.89, 31.59]. It trails independent endpoints by 0.40 points [−1.31, +0.56 for the flow minus endpoints]. The original made a proposal every time, including six negatives with no normalized words. Paired resampling here uses connected components of shared subjects and sentences. Some test cases also contribute to the open study. This comparison addresses refusing unsupported facts within a known inventory. It is not independent confirmation on an unrelated corpus.

[Methods and grades](../results/absence_closed_grade.csv) · [Effects](../results/absence_closed_effects.csv) · [Results manifest](../ABSENCE-RESULTS.sha256)
