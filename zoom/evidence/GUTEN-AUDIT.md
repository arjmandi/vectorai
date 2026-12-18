# Can we compare 66.70% directly with the published retrieval score?

[Audit rules](../GUTEN-AUDIT.md) · [Earlier ranking](GUTEN-RETRIEVAL.md) · [All new paired comparisons](../results/guten_audit_pairs.csv) · [Targets by book](../results/guten_audit_targets.csv) · [What fits](../results/guten_audit_costs.csv)

**We can reproduce the local 66.70% exactly. A matched comparison to the paper still requires the source rankings or an equivalent rerun.** This is an audit of retrieving one supporting passage in a named book. A user would still have to read that passage.

## Public inputs and measurement

An independent [implementation](../src/guten_audit.py) read the [published release](https://huggingface.co/datasets/LumberChunker/GutenQA/tree/5f0f6f10d92a819f8efac7c10c0c983033bbe430) directly, without access to the private prediction bank. It verified the revision, question ordering and [saved rankings](../output/guten_ranks.npz), then applied the first-hit rule in the [authors' evaluation notebook](https://github.com/joaodsmarques/LumberChunker/blob/9ad0173f42e15f945830cb76fb56e072e82fbd74/Code/Retrieval_Granularities_Eval.ipynb). Retrieval is within one book. A hit means that the entire specified string occurs within a single returned passage after lowercasing. The first matching rank contributes one hit. Its discounted gain is the reciprocal of log base two of one plus the rank. At the first rank these metrics are equal.

We obtained the same complete, discounted and length-adjusted hits, original-passage counts and word totals for **all 10,000 rows** across 100 books, 20 ranking methods and five cutoffs. The audit counted 36,917 passages and 3,000 distinct questions. Every book has 30 questions.

The [LumberChunker paper, Table 1](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4), reports 48.28% recall at one and 77.92% at twenty. The saved first-rank mean in the notebook is 0.482816. A mean of 100 book proportions with exactly 30 binary outcomes each must be an integer divided by 3,000. Multiplication gives 1,448.448. Even six-decimal rounding permits an error of only 0.0015 counts. The paper's two rounded percentages also cannot each result from a count out of 3,000. The original workbook inputs or aggregation therefore need reconciliation. We have no evidence identifying the specific cause. The paper used an OpenAI embedding pipeline. The released Parquet files contain text and identifiers, with no original embedding rankings for a paired test. Subtracting the two reports would mix these differences.

## What changes on the same release?

| Frozen change | Newly found at one | Newly missed | Net change in points, paired 95% |
|---|---:|---:|---:|
| Add the distance score to four initial signals | 136 | 36 | +3.33 [2.60, 4.10] |
| Rerank the five-signal candidates | 274 | 113 | +5.37 [3.97, 6.77] |
| Full system versus the strongest of 19 other recorded rankings | 164 | 89 | +2.50 [1.40, 2.93] |

The last comparison uses the original method pool and reselects the leader in 10,000 paired book resamples. The observed rival combines initial ranks, a MiniLM reranker and a predicted answer margin. It shares the same upstream shortlist. Every published input is familiar. The interval quantifies this comparison only.

At rank twenty, adding the distance score produced ten gains and seven losses, +0.10 points [−0.17, +0.37]. Reranking left every top-twenty hit status unchanged. These results isolate improvements in ordering. The [independent-list experiment](../GUTEN-CONTROLS.md) tests whether the initial signal affects the finished reader.

## Which questions are impossible under this scoring rule?

The exact substring occurs somewhere in 2,474 cases. A generating-passage match occurs in 2,473. Four have literal matches in multiple passages. Of the 526 with no exact match, **172** would match after normalizing whitespace alone, including **94** of the 299 unavailable in the 60-book panel. Unicode compatibility normalization found no additional matches. Joining adjacent passages with a space after whitespace normalization yielded no further matches. We do not know why the remaining 354 strings differ. None of the relaxed checks adds a single hit to any official score.

## Why retrieval does not settle semantic zoom

The strongest system returned the generating passage first in 2,455 cases and the requested literal string first in 2,001. Its top result averaged **363 words**. Without shortening that result, just 18, 126 and 672 whole passages fit the three budgets. Only 14, 93 and 449 both fit and contained the required phrase. This is a check on what the retrieved passage represents. It is not a test of a competing excerpt selector. The [nested reader](ACACIA-BOOKS.md) has to choose the right part of that passage, or supply other evidence, while keeping the context accurate.
