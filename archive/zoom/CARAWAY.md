# Can we zoom to the correct human answer in an entire article?

[Goals](GOALS-UPDATE.md) · [Why overlap alone can fail](evidence/SALVIA.md) · [Natural Questions](https://aclanthology.org/Q19-1026/) · [Data release](https://huggingface.co/datasets/google-research-datasets/natural_questions/tree/e8103d566bef4154c2c12b17c6095ec5275840cc/default) · [Original scorer](https://github.com/google-research-datasets/natural-questions/blob/master/nq_eval.py)

## Purpose

Add a separate transfer panel with independently written queries and human-marked answers. A book may support a correct answer in several places. A Wikipedia page can have unrelated numbers, passages expressing the opposite claim, or no supported answer at all. The new panel tests actual addresses while keeping both ambiguity and absence. Never replace the earlier books, the paired negation task or the 10,000-request cost workload with this panel.

## Sampling and leakage

Use all seven original validation shards of the pinned Parquet conversion, **7,830 rows**, as the evaluation panel. This is a new full-page comparison on public development data, not a result on the hidden test set. Preserve entire released pages and every human annotation. Use the first four training shards in filename order for development. They have one annotation per question. Exclude training rows when their normalized question or title occurs anywhere in evaluation. Divide the remaining training titles by a deterministic hash into fitting and selection groups, with the last quarter reserved for selection. Identify repeated evaluation titles and question strings. Keep all of them. Use whole-title paired resampling.

An earlier project used the MRQA NaturalQuestionsShort subset as development data. Audit overlap against its normalized questions and report both the complete panel and separate seen and unseen strata, without removing overlaps from the primary total. Keep all marking information in separate files. The inference side sees the request, article with original token coordinates, and all candidate boundaries, including irrelevant ones. It must not be handed an annotated paragraph, the indices selected by annotators, any gold answer, a shortlist made with human labels, or a marker of whether the example is answerable. Reader reuse due to pretraining or earlier public data remains possible.

## Source and evaluation units

Use every non-HTML token, in order, preserving the original token spelling and the map to released source coordinates. Count literal whitespace words including punctuation tokens. Never bridge hidden words by a quotation. A quotation can be a **token interval** rather than a byte-for-byte excerpt of rendered HTML. Account for any words that must be split for the budget. Retain every word in all successive views. Use 48, 112 and 224 as hard maxima. Preserve at least all touched sentences containing the existing cues. Test stronger closures and independent direct alternatives. A citation in a table may depend on row and column context.

Use the [original two-vote rule](https://github.com/google-research-datasets/natural-questions/blob/master/eval_utils.py) on validation separately for an existing long and short answer, including yes/no verdicts in the latter. Retain the source's list of alternative human annotations. Report at least the following outcomes under a common 7,830 denominator, each with a separate eligible-only diagnostic.

* Whether a view contains **all** marked text spans for any one supported short annotation. Never count some answers from one annotation and others from another. A yes/no verdict without literal answer addresses gives no credit on this textual measure.
* Whether a view covers an entire marked long answer, and the maximum fraction of one such long answer covered. Include impossible lengths as failures for the first criterion. Report the exact budget ceiling before and after the cue guard.
* Accuracy of a literal answer's full address set. Combine with correct refusal and yes/no verdicts only in explicitly identified decision metrics. Keep positive-only success per total, wrong refusals, incorrect answers and false alarms separate.
* The original exact long and short address scoring conventions for any system emitting those objects, and a distinct score requiring the proposed evidence to be visible. Never compare a conditional subset, partial evidence recall or a related local visibility score to a published official F1.

At each budget compare with the best relevant direct control, including fixed pass overs and query-independent choices with the same observations. Reselect the best comparator on each of at least 2,000 paired draws. Report the mean across widths, the best fixed mean and simultaneous intervals. Freeze the pipeline and all selected parameters separately before opening new evaluation grades. Use the local panel as a source of counterexamples and paired measurements. A competitive claim needs matching labels, source, answer and inference conditions.
