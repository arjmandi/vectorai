# Can a reader find the beginning of an article after a preface is added?

[Question changes](evidence/INTENT.md) · [Earlier context results](evidence/ALTER.md) · [Version contract](REDLINE.md) · [Reading rules](ALTER-SCORE.md)

**What is known.** All aggregate results of the previous context experiment are known. Every old article was an exact suffix after title coalescing. The 20 versions introduced zero, one or two new lines per article. The four families reduced normalized answer accuracy by about seven points. The earlier alignment audit needed access to the prior edition. This new experiment is exploratory. The primary method and the limits below have been chosen before any results of the new method.

**Question.** A standalone reader receives a question and only the articles of the current edition. Its job on this benchmark is to withstand *nuisance* introductions. Can it recover the missing performance on new sources, while preserving clean accuracy? Do learned relations or a simpler local model gain more from such a change? No old question or article from the test set, answer label, source order, indication of the intervention or old response is available to the policy. Its only historical content is the same training registry as before. Each prediction must quote literal positions in the unmodified received text. The answer grades use the benchmark authors' no-alias evaluator on the clean and inserted contexts. Do not repair their reference locations when reporting official results.

## The source view

Take the same [title coalescing](src/two_titles.py) as the current reader. Examine the first four possible starts including the unchanged article. Exclude an empty remainder. Keep the whole text if the omitted material has an explicit correction marker. The guard illustrates a protection against overt amendments and cannot guarantee truth in general. Keep the preface in storage in every case. Give the usual reader a view starting at the selected sentence, then embed the proof back at verified locations in the received edition. Every passage and every quoted span must pass that check.

1. **Training signature.** Allow removal of a short prefix only when the title has one matching nonempty whole suffix in the training registry. The match checks every non-whitespace character. Leave exact full matches alone. Decline an ambiguous match.
2. **Content.** Fit a small predictor for which sentence is a natural introduction to that title. Its features describe the surface match of each line to the name and the form of a typical introduction. No identity, question, relation label, frequency of a title in the evaluation, or sample from a changed evaluation article may enter the fit. Use first lines of intact December training articles as positives, other lines of those articles and introductions of other training subjects as negatives. Include related subjects among distractors. Add a conservative decreasing prior on skipping. Treat the estimated odds as scores. Validate on clean and synthetic held-out training titles before the public follow-up. Include a direct rule looking for an early literal title in the absence of the trained predictor.
3. **Combined.** Use the training match first. Where that evidence is absent, apply the same content rule. This is the main policy. Give the equally wide local reader the same combined privilege. Compare with reading everything and the separate interventions. Do not report the pooled execution cost of shared computations as service latency.

## Tests

Use the 12,576 public 2Wiki questions and every one of the twenty paired releases of [Ho et al.](https://aclanthology.org/2023.findings-eacl.87.pdf#page=7). Report exact answer and token F1, equivalent-answer rates, cut counts, true shifts recovered and clean regressions. Use literal text for auditing movement. Analyze the group on which none of the reference titles occurs in the writer training registry separately. The title subset is determined from original support in grading, never used for selection. Compare the relative reduction within each method to the paper's Table 3. Other papers' absolute results are contextual.

Six primary paired differences in answer exact match, using 5,000 resamples of the original shared-support connected components with every version kept together and a two-sided Bonferroni adjustment:

- Combined flow minus original flow on all 20 versions, with the 20 scores averaged per original question. Show the difference on clean questions as the second test.
- On changed versions compare combined flow with training match alone, content alone and the equally equipped local model.
- Compare combined with original flow on changed versions for the previously unseen reference-title group.

Report a practical success if at least five of the seven lost points return on the changed versions, the clean loss is within one point and there is improvement on unseen titles. State whether intervals support those conditions. A correct answer under these interventions cannot establish reliable updating on genuine revisions. Include counterexamples where a newly added statement changes the answer despite an intact suffix, and report which safeguards fail.
