# Same question or a change of subject?

[Rules fixed before scoring](../ECHO.md) · [Earlier reader](INTENT.md) · [Live costs for edited questions](SECOND.md) · [All results](../results/echo_grade.csv) · [Paired uncertainty](../results/echo_effects.csv)

A paraphrase should usually keep a previous correct answer. Changing “older” to “younger” can reverse it. These cases look almost identical to a similarity search. **Here the most informative sign of a change was whether the new request specified a recognizable operation on facts we already had.** That clue depends on how these two datasets were made.

## A mixed workload

We paired [Jang et al.'s rewordings](https://huggingface.co/datasets/YunahJang/query-robustness/tree/48bbc43c76a4581ab2f62331e455a1f37d9e1482) and [Ho et al.'s changes](https://aclanthology.org/2023.findings-eacl.87/) for the same 500 2Wiki questions. The first collection provides six automatic styles plus 190 human versions in total. Original answer keys agreed after normalization. In 457 of 500 cases the edited key differed. The model sees only the earlier question, its answer with quoted facts, the new question and the supplied articles. It receives no indication of which study supplied the request. The earlier answer can be wrong.

We excluded the 12 initial records seen while examining the data, 49 previous diagnostic records and four mismatched original wordings. The resulting [435 origins](../results/echo_input.csv) contributed 435 distinct edits and 2,759 rewordings. Balance the two sides equally within each origin and weight each origin equally. “Human” is the 149 human variants on 77 eligible origins. The [original paper](https://arxiv.org/abs/2604.10745) evaluates different systems and a different retrieval task. Exact answers from a prior, paid reply and ten supplied articles do not replicate its comparison.

## Exact answer percentages

| Second-turn rule | Changed request | Rewording | Human | Balanced |
|---|---:|---:|---:|---:|
| Always copy | 5.52 | 85.52 | 83.89 | 45.52 |
| Start again | 88.28 | 53.45 | 38.93 | 70.86 |
| Always try compatible facts first | 92.41 | 53.45 | 38.93 | 72.93 |
| Copy on character similarity | 47.59 | 70.74 | 41.61 | 59.16 |
| Copy on BGE similarity | 19.77 | 70.84 | 61.07 | 45.31 |
| Copy on Quora duplicate classifier | 74.48 | 78.81 | 77.85 | 76.65 |
| Check operation, start again if changed | 87.36 | 83.49 | 81.21 | 85.42 |
| **Check operation, reuse compatible facts** | **91.49** | **83.49** | **81.21** | **87.49** |
| Same operation check with the local writer | 90.34 | 83.16 | 80.54 | 86.75 |
| Try a compatible fact, otherwise copy | 91.03 | 85.52 | 83.89 | 88.28 |

The primary rule compared the requested operation, entities and roles with the previous reading. If recognized as changed, it used matching facts where possible or read afresh. With a matching or unresolved operation it kept the old result, subject to version and quotation checks. The final row is a simpler, more aggressive control that did better on average. Neither rule bounds the risk of copying a wrong answer.

The six prespecified paired differences in balanced exact points favor the primary by +16.63 [14.63, 18.69] over a fresh read, +14.56 [12.97, 16.18] over unconditional reuse attempts, +41.97 [39.52, 44.30] over copying, +10.84 [8.41, 13.43] over the [Quora model](https://huggingface.co/cross-encoder/quora-distilroberta-base/tree/f62e7a4b20b97195c2868e53ec59126df5eac743) and +2.07 [0.91, 3.39] over discarding the facts on a change. The +0.74 [−0.90, 2.49] over the local writer is inconclusive. The 95% ranges use a Bonferroni adjustment and 10,000 resamples of 407 connected groups of support titles. The largest contains four origins.

Even a [threshold selected using all the test answers](../results/echo_oracle.csv) gave at most 73.20% for character similarity, 72.93% for BGE and 79.85% for Quora on the flow writer. This compares one-dimensional copy thresholds followed by the same attempt at reusing facts. The [proof](../THEORY.md#378-which-requests-justify-bringing-back-an-old-answer) covers that limited family only.

## Why this should not be a default policy

The parser marked **425 of the 435 edits** as changes but only **88 of 2,759 rewordings**. It could not resolve 2,651 rewrites. Keeping the old answer in those cases was usually effective. The same choice failed on **all ten** unresolved edits. Seven of those ten replies matched the earlier key. This is a concrete case of an operation becoming stale while the source stays unchanged.

In the balanced calculation, 49.59% of requests copied, 48.42% used a previous fact and 1.99% read afresh. The fraction both copying and wrong was 7.92%. Those are action counts. All alternatives were precomputed for this quality experiment. No time ratio follows. In the actual distribution of the 3,194 eligible requests without reweighting, exact accuracy was 84.47%. Using all 3,690 released requests gave 84.50%.

**Implication.** An unresolved request should be treated as uncertainty in a general-purpose reader. Here it mostly identifies a particular source of paraphrases. The [branch counts](../results/echo_status.csv) do not show that the parser understood the human requests. A stronger test would have the same authors write both paraphrases and meaning-changing questions with identical styles.
