# Which words should we distrust after a change?

[Original diagnosis](ALTER.md) · [Test and six comparisons](../LEAD.md) · [Fitting rules](../LEAD-FIT.md) · [Questions about a different fact](INTENT.md) · [Decision code](../src/lead.py)

**Most of the recovery came from recognizing a familiar article.** A new reader recovered seven points on 20 public sets of distracting introductions. We could not establish that it improved accuracy when none of the reference titles appeared in the previous training registry. An introduction containing an actual change can also defeat it.

## A fresh request in a changed edition

The reader receives the current articles and a question. It has no old response, old version of the evaluation example or bit saying whether there has been a change. It has the training registry used in the original experiment. It can start at any of the first four sentences, keeping the whole text in storage. If the remaining article matches a training text under the same title, ignoring whitespace, we can identify its beginning. Preserve a whole match and decline ambiguous moves. Otherwise use a model of what an introduction that fits this title looks like. Give each proposed skip a penalty. Block a skip across explicit corrections. Map each returned quotation back to the untouched source and check it.

The [classifier](../results/lead_model.csv) learned on **139,847** training titles. It had 27 features and occupied 186,064 bytes. The [chosen penalties](../results/lead_selection.csv) on 7,327 reserved training titles found 98.17% of simulated displacements, but also made 34 unwanted changes on clean documents. Those tests used introductions from other titles in the same reserve. The real challenge behaved differently.

## What actually helped?

Each of 12,576 public questions appears in 20 versions. Average each question's scores over its versions before comparison. Exact match and token F1 use the [authors' normalization](https://github.com/Alab-NII/multi-hop-analysis/tree/5831c482efc72e6c543946a2ff8956eddc3a29ed) without alias credit. The [independent scorer](../results/lead_verified.csv) agreed within published rounding on four answer measures for all 105 combinations of policy and edition.

| Starting point and writer | Exact % | Token F1 | Same normalized answer as on its own clean input % |
|---|---:|---:|---:|
| [Read from the top](../results/alter_means.csv) | 79.45 | 84.52 | — |
| Literal title near start of line | 80.55 | 85.40 | 91.83 |
| Learned introduction only | 84.18 | 88.24 | 96.52 |
| Exact training match only | 86.31 | 89.85 | 98.42 |
| Training match then learned, local writer | 85.68 | 89.29 | 99.06 |
| **Training match then learned, flow writer** | **86.45** | **89.98** | **99.22** |

[All groups](../results/lead_means.csv) · [Paired uncertainty](../results/lead_effects.csv) · [Shifts](../results/lead_shifts.csv) · [Execution](../results/lead_run.csv). The controls vary the opening rule. Even the content-only reader uses training information later. The same combined opening rule was also given to the equally wide local writer. Sharing parts of the computation among variants makes the execution log unsuitable for a service-speed comparison.

The combined reader recovered **7.003 points** [6.091, 8.003] over reading from the top. It gained 2.278 [1.864, 2.880] over content alone, **0.142** [0.005, 0.345] over the training match, and 0.776 [0.288, 1.509] over the combined local reader. Clean accuracy fell from 86.55% to 86.49%, a loss of eight correct answers and **0.064** [0.015, 0.155] points. The bounds use 5,000 resamples of 7,079 groups linked by shared supporting titles with all versions kept together and a family correction for six comparisons. The largest group covers 2,834 questions. The earlier intervention results were known. This follow-up is exploratory.

On the **3,307** questions without a single reference title in the training registry, exact accuracy on changed editions rose from 81.26% to 81.57%, **+0.308 [−0.127, 0.767]** points. There was less to recover here. Reading from the top had already achieved 81.77% on clean inputs in this group. Two goals cleared their margins, recovering five points overall and losing less than one point on clean inputs. The third, a reliable advantage on unseen supporting titles, **remains open**.

## Comparing the four disturbances

| Relative loss of exact answer accuracy, % | Unrelated | Related | Both | Both reversed |
|---|---:|---:|---:|---:|
| Ho et al., answer and entity supervision | 7.73 | 2.80 | 8.38 | 13.12 |
| Original flow reader | 8.05 | 8.02 | 8.34 | 8.41 |
| Combined reader | 0.063 | 0.002 | 0.103 | −0.004 |

[Ho et al., Table 3, 2Wiki row 3](https://aclanthology.org/2023.findings-eacl.87.pdf#page=7) · [Original losses](../results/alter_delta.csv). Divide the decline by each system's own clean score. Smaller is better. These are averages over five versions per type. The paper's system and ours use different training procedures and information. We developed our opening rule knowing the form of the disturbance. This direct comparison of relative losses offers no evidence of a general advantage on other kinds of edits.

## What is the decision risk?

A training match alone identified all 434,537 starts it moved correctly. That accounts for only 43.19% of the 1,006,080 title occurrences with a displacement. The combined reader recovered 750,115 starts exactly (74.56%), but skipped material in 4,820 unshifted occurrences. It unnecessarily changed 373 of 125,237 article starts on the separate clean input. Finding every start is unnecessary for answering every question. It matters much more which titles the answer uses.

**A counterexample we can reproduce.** Suppose the old article names Ren as editor. Prepend “Kai is now the sole editor, despite the credit below.” The suffix still matches perfectly, the phrasing escapes our short list of correction markers and the old quotation naming Ren verifies at the new address. The [executable example](../tests/test_lead.py) demonstrates that the evidence passed downstream can omit the answer. A safe system needs to account for the authority and content of new claims and for the date the user is asking about. Keep the prior edition available as history and surface disputed facts for another read. Do not silently discard a new line in a live source.
