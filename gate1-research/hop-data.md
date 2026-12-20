# Which natural texts actually test composition?

A question about the subject before an adverb tests binding. It does not show whether a compact representation can recover a chain of relationships across passages. Here are two candidate sources for the latter task.

## SearchQA exposed a selection problem

The [SearchQA paper](https://arxiv.org/abs/1704.05179) and [original data](https://github.com/nyu-dl/dl4ir-searchQA) describe question-associated search snippets. The [MRQA release](https://github.com/mrqa/MRQA-Shared-Task-2019) supplies 16,980 development records. The local gzip has MD5 `9217ad3f6925c384702f2a4e6d520c38` and the SHA-256 in the [inventory](actor-inventory.json). We treated snippets as source text only. We ran no retrieval system.

The [phrase scanner](actor_inventory.py) finds 1,029 active and 136 passive matches in 972 distinct contexts. Just 118 contexts have multiple distinct candidate events. Only nine ordered pairs match the last argument of one phrase to the first of a second. [Inspection by source and interval](actor-link.json) exposes repeated paraphrases of a symmetric marriage, different people reduced to the same incomplete name, and names truncated at an initial or line break. The sentence pair in source 7216 linking a firing to a new employer is a plausible literal match. A match count cannot justify treating all nine as verified distinct role chains. We keep this result as a negative feasibility check for this extraction rule.

## A ready-made alternative with annotated intermediate steps

[Trivedi et al., MuSiQue, TACL 2022](https://aclanthology.org/2022.tacl-1.31/) explicitly compose single-hop questions. The [authors' release](https://github.com/StonyBrookNLP/musique) documents MuSiQue-Ans, the license and possible reuse of seed questions. This study uses the local 2,417-row development JSONL with SHA-256 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`. The [inventory](hop-inventory.json) found 1,252 two-step, 760 three-step and 405 four-step questions. Each supplied step answer occurs verbatim in its own annotated paragraph or title. That is a character check. A substring may still cut across a public piece boundary.

Each document contains **all titles and paragraph texts in supplied order**, including distractors. Join each title to its paragraph with one newline and neighboring paragraphs with two. The median full input is 2,321 public pieces or 10,312 UTF-8 bytes. The cap for this experiment is 1,536 pieces. At 2,048 bytes a raw ten-bit region per piece and a 32-byte header still leave at least 768 bits for projections. This length restriction selects short texts and makes generalization to books or the full benchmark unwarranted.

The [split](hop-split.json) contains all 88 qualifying items. There are exactly 20 paragraphs per item here. Connect items sharing a numbered source question, a normalized paragraph, an exact 24-piece run or a case-folded 16-word run. Put the first six qualifying items, the separately inspected first corpus row and all their connected neighbors in development. Flag any overlap with the actual prior training data as development. The [split builder](hop_split.py) regenerated 262,144 local NewsQA training positions and verified the digest. No training overlap was detected by these rules. Pretraining and earlier unrelated work may still include these documents. Connected groups are the resampling units. The screen does not prove statistical independence.

| Split | Documents | Groups | Paragraphs | Steps | Pieces | Source bytes |
|---|---:|---:|---:|---:|---:|---:|
| Development | 52 | 4 | 1,040 | 121 | 71,142 | 306,906 |
| Reserved | 36 | 19 | 720 | 78 | 49,566 | 208,592 |

## Two question interfaces and separate grading

* **Original question.** A fixed public extractive head operates on the entire reconstruction in overlapping windows. It receives the original natural question without decomposition. No step answer, support number or title list accompanies it.
* **Explicit composition.** A separate interface receives the benchmark's step questions with unresolved placeholders. This is additional task information. The [reader](hop_prompts.py) instantiates a later reference using its own preceding prediction. A small public wording table converts structured predicates into questions. There is no source-specific template table or gold bridge answer. The first direct question is never used as a bridge.

The [grader](hop_grade.py) sees the source after the read. A verified step requires exact case-sensitive wording at a token interval of the annotated answer within its specified support paragraph, plus all eight available neighboring pieces on either side up to the paragraph boundary. Count every unavailable interval as a failure. Record normalized answer and local token F1 separately. The original question uses the last step's evidence. A verified chain requires every step. Separately count preservation of an exact answer neighborhood at a valid location, and preservation of every piece of every supporting paragraph. These last two are source-side diagnostics and do not imply an answer.

This is a local compression test on an answerable subset. No system predicts official support sets, so these metrics cannot be ranked against the leaderboard. The [tests](test_hop.py) include an answer returned at the wrong occurrence, a correct answer with altered local evidence, propagation of an erroneous bridge and grouping by transitive overlaps.
