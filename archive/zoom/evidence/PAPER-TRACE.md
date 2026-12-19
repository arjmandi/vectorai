# What produced the seven-point lead on scientific papers?

[Decision review](../../REVIEW.md) · [Frozen intervention](../PAPER-TRACE.md) · [Equation](../THEORY.md#1058-what-part-of-an-external-lead-can-be-credited-to-a-solve) · [Original study](LADDER.md) · [Reproduce](../REPRODUCE.md#rh-which-part-of-the-scientific-summary-comparison-requires-the-solver)

**The extraction result holds. Almost the entire lead survives replacing the solve by a single weighted update.** On 96 papers the nested reader led a local four-bit Qwen3 4B Instruct 2507 run by **7.08** ROUGE-L points [5.18, 9.10]. The single update led by **7.02** [5.06, 9.11]. Solving the equation contributed **+0.06** [−0.26, +0.34] relative to that intervention.

This is an exploratory reanalysis. It identifies a useful skill in finding quotations and tests the calculation that chose them. Each level asks for a different scientific summary. The underlying text is still available. There is no question-conditioned book compression, miniature generated direction field, or inference-free summary here.

## What was held constant?

The [selected method](../output/edit-selection.json) combines predictions about complete quotations with predicted improvements from one quotation to another. At each width it solves a weighted graph equation for consistent ratings, then chooses a nested path using all three widths. We kept the predictions, candidate passages, containment rules, weights (0.8, 1, 1), learned edge weight multiplier (6) and 75% contribution from the edge ratings. We substituted just the first degree-normalized update on that weighted graph. Both systems performed the same final path search.

The other direct control is the original development selection. It uses a different mixture (25%), no extra emphasis on the second and third widths, and endpoint estimates. It is an appropriate competitor for the application. The same-weight update gives the cleaner intervention on the solve.

| Paired papers | Solved | One update | Difference [95%] | Original direct | Solved minus original direct [95%] |
|---|---:|---:|---:|---:|---:|
| 1,044 main | 32.72 | 32.74 | −0.02 [−0.12, +0.09] | 32.65 | +0.07 [−0.04, +0.18] |
| 176 transfer | 32.36 | 32.23 | +0.13 [−0.11, +0.39] | 32.53 | −0.17 [−0.50, +0.13] |
| 96 of the main papers, with generator outputs | 32.68 | 32.62 | +0.06 [−0.26, +0.34] | 32.56 | +0.12 [−0.15, +0.41] |

The solve changed **437 of 1,044** main paths. In 215 it helped the mean, in 209 it hurt and in 13 it tied. Of 3,132 individual displays, 889 had a different source address and 887 a different string. Changes in opposite directions largely canceled. The transfer counts were 38 improvements, 24 losses and one tie among 63 changes. On the generator subset the counts were 18, 18 and one among 37 changes.

One weaker unweighted step lost 0.20 points [0.07, 0.33] to the solved mixture on the main set. Plain unweighted averaging scored **32.78**, ahead of the solved reader. Against the best of five direct choices, picked separately by width with reselection inside draws, the solved reader's three differences were −0.13, −0.17 and −0.01. All three family intervals cover zero. Changing the control matters.

[Means](../results/ladder_trace_means.csv) · [Fixed and reselected controls](../results/ladder_trace_paired.csv) · [Changed decisions](../results/ladder_trace_movement.csv)

## Where did Qwen lose?

The 96 examples are the original 33, 28, 22 and 13 papers from the four primary partitions, with two independently specified prompts per level. All 96 complete sentence lists fit the original 16,384-token input limit. We checked every title and every character of the supplied body against the inputs. We rescored the 576 existing generations, using the [corrected cache outputs](TRIANGLE.md) for all 24 affected calls. We applied the original word caps to the generated strings. Neither prompt was constrained to carry exact source positions forward. The graph reader had supervised training on this style of task. Qwen worked from instructions.

| Output | Solve | One update | Qwen, length-directed | Solve minus Qwen [95%] | Solve minus one update [95%] |
|---|---:|---:|---:|---:|---:|
| 48 words | 30.31 | 30.08 | 28.89 | +1.42 [−1.58, +4.45] | +0.24 [−0.60, +1.08] |
| 112 words | 41.70 | 41.70 | 25.85 | +15.85 [+10.86, +21.22] | +0.001 [−0.27, +0.25] |
| 224 words | 26.03 | 26.09 | 22.05 | +3.98 [+2.89, +5.13] | −0.06 [−0.17, +0.04] |

The mean lead was +7.38 against the other prompt and +7.06 when the better prompt could change across widths. Against the length-directed prompt, even the differently tuned original direct comparator retained **+6.96** [5.07, 8.99] points. The headline depends little on which of these readers was used.

### The composition of the references

For each reference position, we checked if any contiguous sequence of at least eight normalized tokens including that position also appeared in the supplied sentence list. We counted overlapping positions once. Tokenization is the same lowercase alphanumeric normalization used by the original score. An exact match under that normalization is evidence of shared wording. It is not proof of how a reference was written.

| Middle target | Papers | Mean fraction covered | Solve | One update | Qwen | Solve minus Qwen [95%] |
|---|---:|---:|---:|---:|---:|---:|
| At least half the tokens covered | 32 | 92.16% | 77.23 | 77.60 | 27.82 | +49.40 [+43.42, +54.86] |
| Less than half | 64 | 3.21% | 23.93 | 23.74 | 24.86 | −0.93 [−2.18, +0.29] |

The difference between these two margins is **50.33** [44.48, 56.05] points. These exact same 32 and 64 examples have the dataset's `rule_validated` and `llm_generated` labels. We cannot separate label source, degree of reuse or difficulty from this comparison. The match is imperfect on the wider panel. On 1,044 main papers, 348 of 359 rule-validated targets and none of 685 generated targets crossed the one-half threshold.

The middle score is not the whole result. Across the three targets the lead on the lower-reuse subset was still **+1.88** [0.47, 3.35]. A lead in ordered word overlap does not by itself establish more accurate paraphrases or better understanding.

[Additive breakdown](../results/ladder_trace_breakdown.csv) · [Wording overlap](../results/ladder_trace_copy.csv) · [Between-group differences](../results/ladder_trace_contrast.csv)

## Does a different evaluator agree?

After seeing the wording effect we [specified a second check](../PAPER-MEANING.md). We kept all five sets of outputs fixed. The same [independent MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) used for the earlier reader evaluation compared each answer against the matching reference. All 96 papers were kept. Cosines below are multiplied by 100. Their units differ from ROUGE-L.

| Reference similarity | Solved | One update | Qwen | Solved minus Qwen [95%] |
|---|---:|---:|---:|---:|
| 48 words | 67.68 | 67.75 | 69.85 | −2.17 [−5.42, +1.02] |
| 112 words | 83.55 | 83.50 | 80.70 | +2.85 [+1.20, +4.43] |
| 224 words | 85.22 | 85.41 | 84.94 | +0.28 [−0.56, +1.14] |
| Mean | **78.82** | **78.89** | **78.50** | **+0.32 [−1.05, +1.63]** |

The mean difference against the weighted update was **−0.07** [−0.35, +0.22]. The 112-word advantage over Qwen did not clear the simultaneous interval across widths [−0.37, +6.06]. On the high-reuse group the 112-word difference was +10.34 [8.02, 12.64]. On the lower-reuse group it was −0.90 [−2.30, +0.50].

As a check of topic information, we paired each output with all 96 references of its level. The solved reader and Qwen each put the matching reference strictly first in **279 of 288** decisions, a difference of 0.00 points [−2.78, +2.78]. The solved reader had a larger mean margin over the closest wrong reference, +2.34 cosine points [0.79, 3.88]. An output can identify a paper while misrepresenting an important condition in it. Neither this test nor the evaluator's cosine measures factual accuracy. This is separate from the [published SciZoom evaluation](https://arxiv.org/pdf/2603.16131#page=5), which uses other procedures, including BERTScore.

[Similarity scores](../results/ladder_trace_similarity_means.csv) · [Paired contrasts](../results/ladder_trace_similarity_paired.csv) · [Contribution of the substitution](../results/ladder_trace_similarity_decomposition.csv) · [Numerical repeat](../results/ladder_trace_similarity_validation.csv)

## Checks, uncertainty and limits

* All 1,220 papers were placed twice in opposite orders, with an allowlist excluding held references. An independent dense incidence-matrix solve matched the reduced solver's path on **all 1,220**. Across 3,660 graphs the largest absolute rating difference was $5.14\times10^{-16}$ or less. This is a genuine graph equilibrium. The original book field generator plays no role in this experiment.
* The two archived readers matched the exact strings, source addresses and original scores of all 7,320 individual replies. Across all eight variants, all 29,280 replies met the limits and retained earlier addresses with no cut detected by the original negative-sentence or required-cue checks. The more expansive [cue list](../src/scope.py) flagged **1,655 missing word positions** in the selected reader alone, counted across views of included sentences. These are possible risks, not confirmed semantic errors. [Guard receipts](../results/ladder_trace_guards.csv)
* Both passes through the independent evaluator matched the earlier retained scores within $1.81\times10^{-7}$. Reversing processing order and changing padding altered no true-reference ranks. Published numerical panels contain scores and local indices, with no manuscripts, generations or embedding vectors.
* We used 10,000 paired paper resamples, keeping all widths together. Tables show pointwise 95% percentile intervals. The files include common-radius 95% bands over the three widths within each comparison, with a separate mean interval. The simultaneous radius is the 95th percentile of the largest absolute centered bootstrap error. When reselecting a direct competitor, it covers the fixed controls jointly before taking minima. The best-per-width comparison can change policies across levels and is a stress test. The best fixed path comparison preserves nesting. The reference bank is fixed for the topic test. No adjustment covers the whole exploratory research program.
* All 24 original central contrasts from the [5,000-draw comparison](../results/ladder_trace_earlier.csv) reproduced. The first grade attempt omitted a zero column in the receipt for readers with no previous result. Restoring that column left the original score archive byte-identical. The first report used a common name for the best prompts and best direct readers. Distinguishing those names left all 780 rows numerically unchanged. All outputs verified again.

**Decision.** Retain exact nested quotation as an independently useful capability. The primary evidence for the 7.08-point lead is a comparison of extraction with prompted writing under a metric sensitive to shared wording. It does not justify a claim that the differential equation enabled better summaries, that Qwen understood less, or that the system beats the best available summarizer.
