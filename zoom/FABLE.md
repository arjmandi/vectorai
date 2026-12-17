# Can we tell which pieces of a story belong together?

[Task and authors](https://aclanthology.org/2022.acl-long.34/) · [Data snapshot](https://github.com/uci-edu/FairytaleQAData/tree/a24ddc17364666b7c13a425b9970c87368b03417) · [Earlier evidence test](TRANSFER-ZOOM.md) · [Goals](PROTOCOL.md)

## A new reader and a new test

Give the reader a whole story including its section boundaries and a short question. Ask it to show where to read, first at most one section, then two, then four. Each wider view must keep every section already shown. Also enforce maxima of 200, 400, 800 whitespace words. Sections are indivisible and always shown in source order. Measure **all** marked sections present, the fraction present, at least one present, words and any loss of earlier text. Report a secondary comparison with only the section limits. For every ceiling require both limits simultaneously. Explicitly report requests whose markings cannot fit even with perfect information.

Use the authors' FairytaleQA split of 232 fitting, 23 validation and 23 test stories. Keep the 8,548, 1,025 and 1,007 questions. The earlier stories were mainly books or articles. These are short narratives and the questions were written by education experts. This is a new evidence task on their release. It is not their published free-answer evaluation. The supplied section marks give coarse evidence. Reading one entire section might be unnecessary and a correct section may still require an inference. No question number, file identity, answer, annotation, other question or grouping information may enter a model. Weight questions within each story equally, stories equally and the three views equally. Also publish raw counts and separate results for multi-section questions, prediction, implied answers and origin. These slices are descriptive. No tuning on individual test stories.

The split totals, schema and fitting records were checked before this note. One fitting story has two distinct consecutive sections marked 5. Treat consecutive rows with the same number as a single unit, preserving both texts. Check all sections and mappings in the release. Separate source and question text from the marks and answers. Keep all original text under the local cache only. Check duplicates across stories rather than assuming that different names guarantee different contents. Report any deviations before grading.

## What does the equation describe?

An answer might require the invitation and its refusal several paragraphs later. The same marginal probabilities that two sections matter are compatible with their being substitutes or with both being essential. Learn a distribution on paths of **needed sections in source order**. This is an ordering convention. It assumes neither chronology of events nor an order of logical reasoning.

Start mass in each section, let it flow toward later relevant sections with a probability of ending the chain at each step. A hidden step can invalidate an otherwise complete answer. The reader can change the probability of showing any section and use the gradient of expected completion to decide which changes can matter. Recover the exact statistics by triangular recurrences. Compare the gradient calculation against direct enumeration on the same scores. Separately test the value of the learned distribution against sorting section scores. The question and story remain fixed when a user changes level. Reopening an existing level may use committed addresses without invoking an encoder.

## What would count as success?

The primary comparison is against a validation-selected direct display at the same three caps, with the same access to learned representations. Target greater complete recovery at all three widths and a strictly positive 2.5th percentile of the average paired difference in 10,000 resamples of the 23 test stories. Report the full table of direct methods, the best observed alternative and an independent fresh choice at each width with no nesting restriction. Show both predictors and decisions. Even exact optimization can harm measured quality if the probability model is wrong. Include an oracle-fit ceiling and the cost of the new procedure. No evidence that this criterion holds on other tasks follows from one success.

Separately, target an exact optimizer using fewer than half as many final candidate sets as direct search, identical decisions on every comparison and measured speed against an efficient compiled baseline. Count all field and bound computations. If a simplified model is faster or just as accurate, say so. The adaptive computation goal in the [original protocol](PROTOCOL.md) concerns expensive model calls. Skipping small arithmetic operations alone cannot meet that goal.

### Comparison with other approaches

[Joint retrieval](https://aclanthology.org/2021.naacl-main.363/), [adaptive combinations](https://arxiv.org/abs/2507.04069), [set scoring](https://arxiv.org/abs/2607.05712) and [hypergraph paths](https://aclanthology.org/2026.findings-emnlp.1530/) address related dependence between passages. Here one forecast must score *every* legal display including partial and nested ones, and the user may change the display limit without looking at the answers or running the original reader again. Include lexical, dense, cross-encoder, learned direct and conditional comparisons on the same inputs. Published scores on other tasks cannot substitute for these comparisons.

Lock the feature and fit rules before opening validation marks for selection. Lock the resulting choices before grading any test display. This is a local record of the work, without external preregistration.
