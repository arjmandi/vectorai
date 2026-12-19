# How many answers does a flattened page put out of reach?

**Preserving both the original cues and additional hard markers unlocks 62, 46 and 29 more possible quotations when we restore the document boundaries.** The more permissive structural rule unlocks 342, 276 and 147. It can split previously protected sentences. These are counts with the answer key. Neither result establishes what the reader will actually find.

[Question](../NUTMEG.md) · [Proof](../THEORY.md#1018-combining-two-different-sentence-protections) · [Boundaries](../results/nutmeg_eval_blocks.csv) · [Feasibility](../results/nutmeg_eval_caps.csv) · [Paired uncertainty](../results/nutmeg_eval_paired.csv)

## Which information came from the page?

In Natural Questions, allowed answer regions include paragraphs, lists, tables and rows. The [dataset specification](https://github.com/google-research-datasets/natural-questions/blob/master/README.md#long-answer-candidates) explains how these regions are derived before any human answer choice. We used the start and end of **every** nonempty eligible region. We withheld the answer annotations until every cut had been independently recomputed. The older guard segmented the stream of visible words using punctuation. An unpunctuated table or list could become part of the same protected sentence as a distant cue.

Across 7,830 question-page pairs with 54,129,165 visible word positions there were 966,734 nonempty regions. Their edges contributed 701,495 additional possible sentence breaks, 175,203 at top level. These are repeated page observations, with 6,930 distinct normalized titles. The longest interval that the older rule would never allow us to split was 20,576 words. Together the intervals longer than 48 accounted for 8,601,576 words.

The conservative rule retains all the older constraints on sentences containing an original cue, a negative contraction, an additional exclusion or an additional stop word. It also retains every wider marker in its structurally segmented sentence. Intersect the two sets of legal boundaries. Compared to the older wide guard, 490,217 cut positions became available. None cut the original cues' protected sentences or the additional hard markers' protected sentences. This reduced the words in intervals over 48 to 8,044,937. Splitting on all eligible blocks without that intersection reduced the count to 5,403,898, but made 2,257,899 cuts available inside the original hard-marker protection. These are possible boundary positions, before any choice to use them.

## Feasible complete answers

Give the grader the exact acceptable source coordinates. A success needs one entire acceptable alternative in at most three excerpts. Keep all 7,830 questions, including the 4,490 without a qualified literal answer. On 887 selection questions the conservative gains had been 10, 9 and 8.

| Protection | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Earlier cues | 3,084 | 3,166 | 3,251 |
| Current wide rule | 2,914 | 3,058 | 3,191 |
| Wide markers with top-level blocks | 3,141 | 3,245 | 3,284 |
| Wide markers with all blocks | 3,256 | 3,334 | 3,338 |
| All blocks plus entire original cue sentences | 3,045 | 3,164 | 3,250 |
| Conservative rule with all blocks | 2,976 | 3,104 | 3,220 |
| Conservative rule with top-level blocks | 2,953 | 3,082 | 3,208 |

For the conservative comparison with the older wide rule, the additional possible answers amount to +0.79 [0.60, 0.99], +0.59 [0.43, 0.76] and +0.37 [0.24, 0.51] percentage points in 10,000 paired normalized-title draws. The simultaneous limits were [0.56, 1.05], [0.40, 0.80] and [0.22, 0.55]. These are exploratory on familiar evaluation pages. The 4,177 questions in the earlier overlap group account for 59, 44 and 27 of the additional cases. The remaining 3,653 account for three, two and two. Only 87 of the latter have an eligible literal answer.

| Additional cases possible with the conservative rule | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Any literal answer on the page | 62 | 46 | 29 |
| One complete long answer | 36 | 61 | 39 |
| Both from one annotation | 30 | 44 | 26 |
| Literal answer present in a single observed window | 57 | 43 | 25 |
| Same with reader length and witness restrictions | 56 | 41 | 25 |
| Exact answer present in the frozen proposal bank | 52 | 37 | 20 |

The original cue, wide and observed-window limits agreed question by question with [GINKGO](GINKGO.md). Both prior groups and the full panel reproduce the wider [KAPOK limits](KAPOK-BANK.md). The geometry was rebuilt twice without answers, rebuilt during both grades and checked by content digest. Grouped counts reproduce the intervals without exposing page keys.

[OREGANO](OREGANO-ZOOM.md) previously lost 166, 106 and 55 literal hits after broadening the cue inventory. A difference of ceilings cannot be subtracted from those empirical losses. A reader can also choose a better or worse placement when both guards allowed a correct one. The [actual display experiment](../NUTMEG-PLACE.md) counts gained and lost answers separately and checks which earlier cues the new screens omit. No boundary rule here establishes semantic fidelity.
