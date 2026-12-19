# Can another reader link evidence just as well?

**Yes.** The 21-point advantage in [the original comparison](SCROLL.md) survives as a finding about the shape of the display. Its reader completed 54.27% of source sets at 4,096 words. Another reader using exactly the same 512 proposed paragraphs, with no paid second look, completed 54.51%. A reader using two additional reviewers reached 55.25%. Neither difference establishes a reliable lead at this width.

[Research decision](../../REVIEW.md) · [Initial question](../NOVEL-CONTROLS.md) · [Placement](../NOVEL-CONTROLS-PLACEMENT.md) · [Exploratory extension](../NOVEL-CONTROLS-TAIL.md) · [Replication](../REPRODUCE.md#ra-can-other-readers-link-evidence-just-as-well)

## What 54.27% can establish

The original experiment let the reader open separate parts of the book. Its strongest continuous rival was an oracle that could inspect the correct addresses. Even this oracle reached only 33.25%. If the first and last required words are more than a budget apart, an interval of that length cannot hold both. A different reader can also choose several intervals. The relevant comparison changes once this is allowed.

| Other reader at 4,096 words | Complete | Difference favoring original, points | Paired 95% interval |
|---|---:|---:|---:|
| Best single interval with correct addresses, earlier test | 33.25% | +21.02 | +18.09 to +24.07 |
| Best unmodified full-book encoder in the first audit | 45.00% | +9.27 | +7.30 to +11.55 |
| Best full-book hybrid in the first audit | 49.38% | +4.89 | +2.96 to +6.41 |
| Tree score per word on the same 512, one fixed comparator | 52.88% | +1.39 | +0.20 to +2.63 |
| Best alternative across the first 148 policies | 52.88% | +1.39 | −0.50 to +2.47 |
| Same 512, no second review or extra propagation feature | 54.51% | −0.23 | −1.82 to +1.18 |
| Earlier development choice with one paid reviewer | 54.59% | −0.31 | −1.52 to +0.92 |
| Best other reader in the enlarged comparison | 55.25% | −0.98 | −2.16 to +0.13 |

The two rows at 52.88% answer different questions. One keeps the same challenger in every draw. The other lets all eligible competing policies contest the lead again, with each title sampled as a unit. The original 5,000-draw single-window interval comes from [SCROLL](../results/window_effect.csv). The new comparisons use 10,000 paired draws. All are exploratory on familiar books.

[Initial contrasts](../results/novel_controls_effects.csv) · [Additional contrasts](../results/novel_controls_extra_effects.csv) · [Which policies won](../results/novel_controls_extra_winners.csv)

## What the smaller displays actually show

The reader is given a fixed book and question. It ranks candidate paragraphs using the [expected fraction of the question explained by each](PATHS.md), divided by paragraph length. It scans this order at each width. It skips any paragraph that will not fit and retains every previously visible paragraph. The word counts use whitespace. Credit requires a complete, aligned copy of every marked paragraph.

| Budget | Original | Best other setting at this width | Difference in points, paired 95% interval | Absolute upper bound |
|---|---:|---:|---:|---:|
| 48 words | 4.45% | 4.90% | −0.46 [−0.79, −0.19] | 5.26% |
| 112 words | 7.83% | 9.86% | −2.03 [−2.79, −1.53] | 17.86% |
| 224 words | 17.56% | 20.30% | −2.74 [−3.67, −2.02] | 40.37% |

A different winner at each width cannot be delivered as a single expanding view. **Using one rule at all three widths**, the original averaged 9.95%. The best alternative averaged 11.61%, a difference of −1.67 points [−2.05, −1.32]. Even when both sides can choose their best fixed version, the gap is −1.61 [−1.98, −1.22]. The earlier development choice, carried into this new nested setting, averaged 10.66%. On the longer, separate 128, 512, 1,024 and 4,096 schedule the original averaged 35.52% versus 37.61%, a difference of −2.09 [−2.94, −1.33].

**The unit of evidence limits the result.** With the correct addresses supplied, only 102 of the 1,861 primary questions could be complete at 48 words. At 112 and 224 the counts were 334 and 748. On all 509 four-source questions the corresponding counts were zero, zero and 16. None of the 386 policies completed any of those 509 at 224. A short exact quotation could be sufficient to answer a question even when a whole paragraph cannot fit. This test makes no claim about that different objective, answer F1 or protected negation.

On the 480 eligible four-source questions at 4,096 words, the original got **12.06%** versus 14.22% without an extra reviewer and 15.19% with one. Those alternatives were chosen retrospectively for this hard group. Keeping all 1,953 requests in the general comparison gave 52.87% versus 54.02% for the strongest other setting at 4,096. All headline percentages weight titles equally, so the ratio of question counts can differ. The [ceilings](../results/novel_controls_limits.csv) include both denominators.

## What was held constant

* The [input checks](../results/novel_controls_inputs.csv) cover 20 full editions, 92,372 paragraphs, 4,696,379 words and 1,953 questions. The original primary group retains 1,861 questions in 19 compatible titles. Candidates for the path, tree and [fragment classifiers](FRAGMENTS.md) agree at all 999,936 slots. The separately trained role reader shares 683,603 proposals across the panel. Its comparison includes a change in retrieval.
* The first pass ran 148 policies. I then identified a disadvantage for rerankers allowed only 32 passages. The [extension](../results/novel_controls_extended.csv) added 56 ways to continue into the remaining 480 and 182 ways to use the 13 earlier classifiers across all 512. Simply filling after the 32 reached 51.41%. The classifier seeing all 512 and both reviews gave the strongest long view. The extra reviews cover 32 candidates per query. They are additional work. These are quality comparisons with matched word limits.
* The [implementation](../native/novel_control.cpp) produced 5,277,006 displays. Each list was frozen before its own scores were calculated. All 7,812 original masks, all their scores and charges, and all four original disjoint upper bounds were reproduced. The [separate 1,024-word check](../results/novel_controls_replication.csv) also recovered the earlier 42.83% with free placement. Requiring retention across the long schedule reduced it to 42.10% for that same reader.
* For every request let the aligned copies of each required paragraph be a set. A passage covers the requirements to which it belongs. Starting with cost zero for the empty set, add each passage once, recording the cheapest cost of every union. Either the last passage belongs to an optimal selection or it does not. This proves the [dynamic program](../src/novel_control_grade.py) by induction and accounts for a single copy satisfying multiple requirements. The bound assumes correct addresses. It is an upper bound at one width at a time.

## Attribution and external comparison

The published components include [BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5), [Answer.AI ColBERT](https://huggingface.co/answerdotai/answerai-colbert-small-v1), and [Ettin 32M](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1) and [400M](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1) rerankers. Their scores come from prior inference on these editions. Applied to the complete book without length tuning, ColBERT was the best of the off-the-shelf encoders tested here. A trained scorer using the same two-stage candidate information improved on this baseline. The 54.51% control uses query features and a direct placement rule. The 55.25% control also uses a local propagation feature. Neither requires an AI to generate a field for a stored book equation.

[NovelHopQA Appendix F](https://aclanthology.org/2025.emnlp-main.1328.pdf#page=14) uses BGE-large-en, seven chunks of 350 tokens and downstream language models. Its reported answer accuracy is a different quantity. No score in these tables is a replication of that complete pipeline. The released results below allow the comparisons to be checked without private text or reference passages.

[Short views](../results/novel_controls_short.npz) · [Long views](../results/novel_controls_long.npz) · [Additional short views](../results/novel_controls_tail_short.npz) · [Additional long views](../results/novel_controls_tail_long.npz) · [All original settings](../results/novel_controls_policies.csv)
