# A date swap with the same words

**Question.** Can a compact equation bind an event to the correct year when the collection contains exactly the same wordpieces in both versions? Swapping two years keeps the full wordpiece histogram fixed. A decoder of a histogram alone would necessarily return the same answer to the same question. The paid order, continuous projected observations and interactions may distinguish the versions.

[Inventory](counter-inventory.json) · [All filter counts](counter-source.json) · [Paired split](counter-split.json) · [Overlap check](counter-overlap.json) · [Construction](counter_source.py) · [Collections](counter_data.py)

## Natural sources, artificial interventions

The [Natural Questions paper](https://aclanthology.org/Q19-1026/) describes naturally issued questions and evidence associated with Wikipedia pages. This local experiment uses the [MRQA 2019 shared task release](https://github.com/mrqa/MRQA-Shared-Task-2019) and its **short-answer development file**. Its 12,836 question records and published checksum match the local copy. The compressed input SHA-256 is `2ba8b2181b520f81b49d62c0e4a23819f33d5dec0e8cf4a623edcda0feb73530`. The [MRQA paper](https://www.cs.princeton.edu/~danqic/papers/mrqa2019.pdf) explains the conversion. Do not equate this local study with the full Natural Questions task.

[Longpre et al.](https://arxiv.org/abs/2109.05052) study knowledge conflicts from answer-entity substitution. The present transformation is a **within-paragraph transposition**. Both years remain available in each version. The original short-answer question is unchanged. Every altered fact is synthetic and may conflict with world knowledge or another statement in the text. Grading follows the annotated position under the transposition. It tests a location and its surface answer, without guaranteeing that an altered story is coherent. [CheckList](https://aclanthology.org/2020.acl-main.442/) motivates keeping behavioral tests distinct from aggregate accuracy. Separate tests are needed for polarity and composition.

## Eligibility

The input has 5,332 unique strings. Restrict to paragraphs beginning with the paragraph marker, a unique detected four-digit answer between 1000 and 2029, one occurrence of that answer in the paragraph, and a prompt without that year. This leaves 531 question rows. Of those, 184 have no other singleton year, 13 cannot meet the exact two-position transposition condition and 12 are other questions outside the selected pair. Keep the remaining **322 rows in 150 paragraphs**. The longest eligible paragraph is 378 pieces. The strict test omits other answer types by construction.

Within each paragraph sort pairs of singleton years by character distance, then by earlier offset. Keep the first pair whose target matches all answer strings and annotated spans, neither date occurs in the question, and swapping the two four-character spans preserves the full wordpiece multiset and changes exactly two positions. Retain every qualifying question for that pair. The unchanged prompt and annotated position must hold for both versions. One year can have multiple pieces, but only one piece in its annotated span may differ. All choices use source and annotation geometry before modeling. No score, embedding reconstruction or predicted answer affects eligibility.

## Split and record geometry

Connect paragraphs sharing a 24-piece run, a case-folded sequence of 16 whitespace words, the complete normalized passage, or a normalized prompt. Compute components over **both** orders. Sort the 142 resulting components by their smallest original passage digest. Assign the first 29 to development and the others to the reserved set. Within each set, group the longest components first into the lightest collection, targeting about 512 positions with a ceiling of 580. Pack intact components only. Retokenize with double newlines between paragraphs, audit the transposition again and pay for every separator. No separator positions or question associations are available for free to the reader.

| Split | Collections | Paragraphs | Components | Positions per version | Changed sites | Questions | Distinct normalized questions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 7 | 31 | 29 | 3,644 | 62 | 59 | 29 |
| Reserved | 34 | 119 | 113 | 17,154 | 238 | 263 | 116 |

Each version gets its own fresh record, with 768 and 896 bytes as two separate rates. The complete collection is passed through the same cased state encoder as the [previous study](relation-registered.md). The reader is asked after writing. The 24-piece checks found zero runs shared across splits, between records within a split, or with the two sets of local calibration positions. The pretrained network may have encountered this material in its original training. The 263 reserved question rows include repeated prompts. Pair uncertainty must use whole collections. All views have at least 224 whitespace words available at collection level and may cross source boundaries. No evidence of arbitrary-book fidelity follows from this test.
