# Can small networks learn to read the same book?

**Replacing both encoders loses detail.** Two small question and passage networks together found all marked evidence in eight passages on 596 of 1,953 requests. The original model did so on 626. An independent trained reranker with richer signals reached 710. The new objective improved the approximation to the scoring function. It did not establish a reliable improvement in evidence over conventional training.

[Hypothesis](../TWINS.md) · [Frozen design](../TWINS-FIT.md) · [Training bank](../results/twins_bank.csv) · [Results](../results/twins_quality.csv) · [Gains and losses](../results/twins_changes.csv) · [Paired uncertainty](../results/twins_pairs.csv) · [Replication](../REPRODUCE.md#dp-replace-the-encoders-one-at-a-time-and-together)

## What do we ask the smaller reader to copy?

For each of 32 directions in a question, the best-matching word in a paragraph determines the contribution to its score. Training a smaller model to recreate the original vector uniformly can waste capacity on directions readers rarely ask about. We tried to transfer three kinds of information, using the same two attention blocks and observations for each model.

- **Vector.** Try to reproduce the coordinates of the teacher.
- **Value.** Also match what the whole paragraph scores and how each direction contributes.
- **Winner.** Add a penalty for the difference between the student's maximum and the score it assigns to the teacher's winning word. If the teacher has several equally good matches, use the first. The penalty is a [convex remainder](../THEORY.md#431-separate-the-cost-of-switching-a-winning-word-from-an-error-in-value) measuring the cost of switching away from the teacher's selected direction. A constant wrong score can achieve zero penalty, so the first two targets remain.

The student receives both roles' shared mean vectors for each WordPiece. It learns how to adjust those averages in context. The training signals come from 16 other editions, 1,643 real book questions, 32,768 auxiliary questions and 32,768 deliberately perturbed strings. We also used 8,192 artificial passage sequences for vocabulary coverage. Perturbed inputs have no reference answer. No question from the other 28 editions entered these fits. The [training prompt and passage checks](../results/twins_bank.csv) reproduced the reference projections without discrepancy before rounding the targets to binary16.

## Which side is harder to replace?

Each row scored **all** paragraphs. Query-only rows retain the teacher's document vectors. Passage-only rows still require the full question encoder. With both replaced, the reader gets neither original vector array. It gets the same masked integer passage sequences, which exclude punctuation the teacher could see before its final mask. Only these readers and the static control can operate entirely from the replacement models after tokenization.

| Replaced | Training | Relative score error | Top-eight overlap | Any in three | All in eight | All in 32 |
|---|---|---:|---:|---:|---:|---:|
| Neither | Original | 0 | 100% | 1,611 | 626 | 840 |
| Question | Vector | 31.45% | 67.92% | 1,554 | 579 | 783 |
| Question | Value | 26.32% | 69.22% | 1,558 | 585 | 801 |
| Question | Winner | 26.76% | 69.05% | 1,561 | 583 | 807 |
| Passage | Vector | 37.11% | 62.86% | 1,562 | 612 | 811 |
| Passage | Value | 35.01% | 62.51% | 1,545 | 593 | 801 |
| Passage | Winner | 34.32% | 63.18% | 1,559 | 606 | 803 |
| Both | Static means | 54.33% | 52.55% | 1,510 | 549 | 773 |
| Both | Vector | 41.55% | 59.58% | 1,554 | 590 | 813 |
| Both | Value | 38.43% | 58.97% | 1,537 | 577 | 795 |
| Both | Winner | **36.90%** | **59.77%** | 1,552 | **596** | 809 |
| Other inputs | Trained reranker | — | 62.63% | 1,720 | 710 | 887 |

One side can be harder to copy while leaving more useful evidence intact. Replacing just the question encoder retained more of the teacher's addresses than replacing just the writer. It lost more complete answers. The joint winner model gained 41 complete cases and lost 71 relative to the teacher. Its 30-case net loss is 1.54 percentage points. At eight it completed **two of 509** four-piece cases. The full model completed one.

With equal work weighting the winner penalty on both sides reduced error by 1.57 points [1.04, 2.17] and increased overlap by 0.90 [0.20, 1.51] versus value training. The completion difference of +0.97 points had bounds of −0.12 to +2.16. Against vector training, error improved 4.71 points [3.37, 5.81] and completion by 0.40 [−0.76, 1.58]. With only the question replaced the penalty actually increased error over value training by 0.43 [0.03, 0.69]. These are simultaneous percentile intervals for 18 paired comparisons over 19 works. The test books are familiar. [Every per-edition count](../results/twins_editions.csv)

## The size of the gain we still need

The two trained corrections have 180,672 and 206,400 parameters. With the lookup file and tokenizer the deployed files occupy **13.99 MB**, compared with 134.32 MB for the original weights and tokenizer. The lookup is converted to binary32 in the current implementation. The book vectors themselves take **1,039.71 MB** in binary16 with the passage directory. Changing the network leaves all 16.77 billion direction and position comparisons in the exhaustive test.

Building the two extra banks took 435 seconds on a busy CPU. Fitting the chosen pair took 247 and 439 seconds. In the [batched test](../results/twins_test_checks.csv), writing the 20 books from masked IDs took 28.59 seconds for the winner model, forming the 1,953 questions from IDs took 0.23 seconds, and all similarities took 14.20 seconds. Those bulk measurements exclude obtaining passage IDs from raw text. They cannot establish a speed ratio for a new question. A smaller network helps only if it preserves enough information to avoid sending the same request to a second, more expensive system.
