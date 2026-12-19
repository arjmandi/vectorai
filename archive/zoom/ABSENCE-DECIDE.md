# Decide when to answer, including an unseen kind of question

[Source](ABSENCE.md) · [Span distribution](ABSENCE-FIELD.md) · [Readers](ABSENCE-DEPTH.md)

The original 2Wiki writer produced an addressed quotation for every requested slot. In the new data we know the frequencies and coverage of the training cases and have seen training losses for the first new models. The new validation and test outcomes have yet to be computed. The following comparisons govern the first grade.

## Returning words to a reader

For the fixed-property reader there are 11,390 distinct combinations of title, sentence and property from the matching test folds. Multiple source questions can lead to this exact operation. Keep the **first** reference in fold and file order on all of them. Report the six occurrences of inconsistent reference lists. Keep them in the primary panel. No answer lookup from the other panels. Each open fold consists of every published test row, preserving repetition.

For each learned field, debit the null endpoint scores at the first special token. The single answer with largest adjusted score has confidence $b$. With unit temperature, $b$ is a log odds against the empty configuration. Compare one phrase with the highest scoring disjoint collection if its score is positive. If no nonempty set has positive score, use the best single span for proposals. Allow multiple proposals only if trained with the corresponding likelihood. The primary method uses the set-valued proposal for the set model, otherwise one phrase. Join distinct literal intervals in source order using a single space. No removal or reordering to match a reference. A stored absence is distinct from a string the evaluator normalizes to nothing.

A fixed threshold of zero tests what the fitted model already believes. For the primary **tuned** readout maximize official F1 over all thresholds on each method's own development split, or on `select` for fixed properties. Include the option of always answering. Use strict acceptance $b>c$, treat exact ties as a group and choose the more conservative threshold on an F1 tie. Leave the first test scores sealed until the selection procedure is fixed. Include a separate threshold trained for one quotation with the set model. Show the difference in the number of views later judged to have no support. The threshold may accept or withhold any proposal. It cannot change the contents of a quote. Include the older 2Wiki writer, whose special tokens were never trained to estimate absence. Its extra confidence controls use the best minus second best and the normalized mass of the best interval among nonempty choices. Choose on `select` only.

## Primary contrasts

Use a two-sided family of six contrasts and keep all negatives. Scope each result to these inputs. Use exact source triples, answerable cases and unsupported answers to explain the differences.

1. For fixed roles compare the full set-valued flow with the unmodified pretrained 2Wiki flow that always proposes a span.
2. Compare with the learned local control at the same width, bank size, depth, schedule and loss.
3. Compare with the same flow architecture trained with separate endpoint losses and a null position.
4. Over the open tasks, compare the complete jointly trained set reader with its matched independently normalized endpoints.
5. Compare the reusable basis with the matched local source model on the open tasks. Both use a frozen question embedding from BGE. The input substitutes X for the named subject. The known subject still enters the source encoder.
6. Compare the reusable basis with an otherwise similar model that sees the 32 query coefficients inside the article encoder. This control pays for an additional learned projection. It can reuse neither the question-dependent article features nor a cached answer to a different question.

Use paired component resampling. For the closed track form components of requests sharing a normalized subject or normalized sentence. For the open task, each of the 120 property types occurs in two test folds. Give each property a single resampling weight across all its occurrences, recomputing F1 inside each fold before averaging. Also report paired subject and independent-question diagnostics. Resample at least 5,000 times and report Bonferroni intervals for the six contrasts plus unadjusted intervals. No claim that properties are a random sample, that questions in one fold are independent, or that trained weights are fixed across imaginary repetitions of fitting.

## Ancillary checks

Keep open labels out of the closed model decisions. Compare compulsory answers and abstentions. Report official positive precision, recall and F1, false positive counts on negatives, empty answers on positives, literal source positions, stricter ordering, changed answers, common approaches to repeating an identical question, unknown subjects and costs. Fixed-property performance cannot be compared to methods held out by relation. A strong comparison on exact published inputs may use the published table as a landmark. It cannot ascribe superiority to a particular part of the system unless that comparison has been controlled. A subsequent adaptive-service plan will be frozen separately.
