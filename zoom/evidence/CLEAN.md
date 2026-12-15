# Can Vectorai compete with a reader that already shares work?

**A large speed advantage on a fixed menu, a quality deficit on extracted evidence, and no advantage over a matched local reader.** The public checkpoint can respond to new statements. Our small system shares work across a fixed set learned during training. We cannot transfer the time ratio to arbitrary questions about a book.

[Saved-score plan](../CLEAN.md) · [Service plan](../CLEAN-LIVE.md) · [Order test](../PERMUTATION.md) · [Commands](../REPRODUCE.md#bb-comparing-packed-evidence-readers)

## What is comparable

We used [Laya Evidence v2](https://huggingface.co/subhamoybasu/laya-evidence-v2), release seed 13. Its [published results](https://github.com/subhamoy-basu/laya-evidence/blob/main/results/v2/final/summary.md) and [overlap analysis](https://github.com/subhamoy-basu/laya-evidence/blob/main/docs/data.md) are public implementation evidence. We evaluated saved predictions and separately ran the actual engine with its weights. On the [ContractNLI](https://stanfordnlp.github.io/contract-nli/) test split, compare each document with all training and development documents by Jaccard similarity over distinct strings of eight consecutive lower-case alphanumeric words. Fourteen reach 0.5. We use 109 less overlapping documents for these quality comparisons and all 123 for service cost. This filter cannot exclude all similarities or pretraining overlap. Every model sees the same supplied source boundaries.

The test asks for binary support locations and their polarity for all 17 known statements. Evidence F1 counts correctly selected span and statement pairs even when a document is silent on a given question. Topic AP averages precision over rankings by statement. For the common display score we use the same additive rule to show 48, 112 and 224 words per statement, irrevocably adding whole quotations. Average the percent of discussed statements receiving all their marked text at these caps. Verdict correctness is outside that measure. It is an additional display task.

## Saved predictions

We [reproduced 14 of 14 reported aggregate values](../results/clean_parity_external.csv) to the published precision for the two splits. The one-pass alternative used our [nonempty evidence law](NONEMPTY.md) with learned occupancy multiplied by the probability of discussion. The local direct control uses the same initial reader features and a simpler classifier.

| [Model](../results/clean_scores_external.csv) | Evidence F1 | Topic AP | Precision at 80% recall by topic | All evidence at the three caps |
|---|---:|---:|---:|---:|
| Public BERT specialist | 73.63 | 80.46 | 70.31 | 66.00 |
| Public Laya | 74.59 | 84.77 | 77.47 | 66.79 |
| Vectorai one pass | 72.81 | 83.37 | 73.44 | 67.97 |
| Direct, same inputs | 72.84 | 83.63 | 74.73 | 67.94 |
| Add BERT on every item | 77.11 | 85.61 | 78.05 | 68.99 |
| Direct, also with BERT | 77.10 | 85.62 | 78.11 | 68.86 |

The [three primary differences](../results/clean_diff_external.csv) between the one-pass model and Laya used paired 98.33% intervals. Evidence F1 changed −1.77 points [−3.86, +0.21], topic AP −1.40 [−2.94, +0.19] and complete evidence within the three budgets +1.18 [−0.03, +2.36]. No comparison demonstrated a win at this adjustment. Paying for the public BERT specialist on the entire collection can improve the aggregate scores. The last two rows show how little difference remains between the equation and the matched alternative with those extra inputs.

The overlap split matters. In the [14 similar documents](../results/clean_scores_first.csv) Laya had 82.12 evidence F1 against 74.59 in the other 109. The corresponding one-pass figures were 80.56 and 72.81. The small group differs in several ways. This alone does not demonstrate memorization.

## Live comparison

The service scored all 123 documents on CPU with two threads. We grouped four documents by digest order, kept the last partial group and alternated service order. Charge the full source, all 17 statements, tokenization, all inference, thresholding, common quotation selection and serialization of original text. The table reports one warm pass, plus separate setup. It used the official list order for statements. The released probability threshold for Laya was 0.88.

| [Service](../results/clean_live_time.csv) | Warm s | Setup s | [F1](../results/clean_live_scores.csv) | Topic AP | Full evidence |
|---|---:|---:|---:|---:|---:|
| Laya, up to 4 at once | 3,777.47 | 1.95 | 74.63 | 84.74 | 66.73 |
| Laya, up to 17 | 1,129.31 | 1.95 | 73.32 | 83.41 | 66.25 |
| One pass | 79.66 | 2.64 | 72.81 | 83.37 | 67.97 |
| Direct, same features | 80.71 | 2.64 | 72.84 | 83.63 | 67.94 |
| Six layers | 41.25 | 2.64 | 72.54 | 82.27 | 67.43 |
| Lexical | 3.10 | 0.04 | 64.58 | 73.92 | 63.93 |

The [speed ratios](../results/clean_live_ratios.csv) for the one-pass system were 47.42 [45.64, 49.44] against four, 14.18 [13.57, 14.83] against seventeen and 1.01 [0.96, 1.07] against the direct local alternative. Time intervals resample 31 groups. [Quality differences](../results/clean_live_diff.csv) resample documents. Against four, F1 fell 1.82 points [−3.50, −0.17], outside the intended one-point margin. Against seventeen, F1 fell 0.51 [−1.95, +0.92]. The interval cannot establish equivalence. The complete display measure rose 1.24 [+0.28, +2.19] and 1.72 [+0.72, +2.73], respectively. These are individual intervals in a later comparison. Hardware, load, model sizes and support for new statements differ.

## A reproducibility issue that F1 barely sees

The live and saved scores differed. We kept the same public checkpoint, engine, CPU and passages. We compared official list order with the order produced by the [release's seeded grouping procedure](https://github.com/subhamoy-basu/laya-evidence/blob/c03ccbd2b0537a11ead74e6746c1dc2578eec7cc/src/laya_evidence/experiments.py). At 17 the set of neighbors stays the same. At four both the order and neighbors may change.

| [Change under a new order](../results/permutation_changes.csv) | Four | Seventeen |
|---|---:|---:|
| Evidence scores crossing threshold / 171,037 | 269 | 164 |
| Requests with changed positive locations / 2,091 | 237 | 151 |
| Requests with at least one changed view / 2,091 | 1,863 | 1,620 |
| Changed views / 6,273 | 4,560 | 3,660 |
| Fraction of views changed | 72.69% | 58.35% |
| [Evidence F1 change on the 109](../results/permutation_diff.csv) | +0.34 [−0.38, +1.09] | −0.24 [−0.75, +0.27] |

A quotation planner uses the whole vector of scores, including those below threshold. Near ties can therefore move a quotation long before a binary prediction changes. The [invariance condition](../THEORY.md#256-when-are-answers-independent-of-the-order-of-the-questions) identifies a requirement for caching. For stable citations, fix the pack order and document order, and include packing configuration, thresholds and checkpoint identity in the cache key. This is a two-order sensitivity test. It does not show how often any possible ordering will matter or which output is better for a person.
