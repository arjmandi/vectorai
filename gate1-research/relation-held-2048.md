# Natural relations at 2,048 bytes

**No field win in six primary comparisons.** The evolving attention reader verified 1,515 of 2,362 answers. The strongest direct readers verified 1,519. Every field success was also recovered by at least one of the eligible direct methods. The best single direct method still missed two answers that the field got right. Both statements matter because the reader must choose its method before it sees the questions.

[Registration](relation-registered.md) · [Locked protocol](relation-lock.json) · [Raw records](relation-held/) · [Packet audit](relation-held-2048-audit.json) · [Every reader](relation-held-2048-summary.csv) · [Paired comparisons](relation-held-2048-comparisons.csv)

## Paired results

All 52 reserved MRQA RelationExtraction collections completed, covering 1,675 passages, 66,919 cased positions and 2,362 question records. Each of the 19 physical arms wrote 52 independent records. Validation checked all 988 packets before aggregation. Each deployed record costs exactly 2,048 B. The rate is per collection, not per passage.

| Primary outcome | Field | Best direct | Gain in points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Centered state error ↓ | 4.837% | 4.174% policy | −0.664 | [−1.020, −0.363] | [−1.192, −0.236] |
| Verified | 1,515 | 1,519 stack and policy | −0.169 | [−0.684, 0] | [−0.897, 0] |
| 48 exact words | 817 | 885 policy | −2.879 | [−4.528, −1.325] | [−5.450, −0.697] |
| 112 exact words | 446 | 477 policy | −1.312 | [−3.458, −0.081] | [−4.583, 0.051] |
| 224 exact words | 159 | 170 policy | −0.466 | [−2.147, 0] | [−3.037, 0] |
| Mean zoom | 20.068% | 21.620% policy | −1.552 | [−2.941, −0.352] | [−3.590, −0.042] |

All four answer counts use the same denominator of 2,362. Positive favors the field, with error differences reversed. Each of 10,000 paired resamples draws 52 whole paid collections with replacement and reselects the strongest eligible rival for each outcome. The seed was 474560. Bonferroni limits cover six outcomes at both registered rates. The error, 48-word and mean zoom intervals favor direct selection even after adjustment. The intervals for verified answers include zero. The comparison to a fixed arm alone would miss the advantage of selecting a reader by its fit to a collection.

The field recovered 66,434/66,919 positions, compared with 66,431 for four direct updates (stack), 66,433 for sixteen direct fractional updates at matched derivative count (tied), 66,523 for the direct selector and 66,917 from the uncompressed states. No compressed arm reconstructed an entire collection exactly. The strongest of the five generic state codecs had 84.564% error. It would be misleading to compare the field only against those codecs. The ten direct readers using the same measurements are the closer test.

## What failed

[Question partition](relation-held-2048-partition.csv) · [Per-collection counts](relation-held-2048-sources.csv) · [Disagreements](relation-held-2048-evidence.json) · [Exact replays](relation-held-2048-witnesses.json)

The frozen readout on full embeddings verified only 1,534/2,362. All 2,362 had a reachable annotation under the span rule, with multiple intervals on 82. The field retained 1,513 reference successes, lost 21 and gained two. It answered 47 more questions with the right normalized words at an unaccepted interval. Of the 21 lost reference hits, six kept the interval and changed the words. Fifteen moved to another interval. Improving lexical recovery alone may leave many readout failures.

Against the preregistered first winner in a tie (stack), both got 1,513, the field alone two, stack alone six and neither 841. We [replayed](relation_witness.py) the first instance of each observed discordance type. All eight single-prompt results matched the recorded traces. The following interventions put source pieces back **only in the diagnostic**, after scoring.

* **Author.** On collection 13, question 34, the field said “Mark Schultz” for the author of Xenozoic Tales. Stack said “Mark Davies”. Replacing just the surname at position 775 repaired stack. Ten direct methods including the selector already verified the answer.
* **City.** On collection 13, question 21, the field gave “Västershs” for where Einar Billing died. Stack recovered “Västerås”. The field had substituted “sh” for “å” at 505. Restoring that one piece fixed the answer at the same interval.
* **Boundary.** On collection 2, question 39, both reconstructed “Greenwood Village” at the annotated span but answered “Greenwood Village, Colorado”. An eight-piece neighborhood contained no errors. Restoring a 48-piece neighborhood changed “Black” to “Lake” at 911 and restored the separator at 920. That sufficed for both. The joint intervention alone cannot identify which edit mattered.

## Price and decision

The [completed single-piece follow-up](relation-repairs.md) isolates the two errors in the boundary case and tests every reference loss, including cases with no successful single restoration.

[Measured costs](relation-held-2048-costs.csv) · [Attention training](relation-law.md) · [Other shared assets](RELATED.md) · [Replay](REPLAY.md)

The 52 field packets total 106,496 B against 258,726 UTF-8 bytes. They pay 1,664 B in headers, 56,385 B for ordered region membership, 387,576 sign bits (48,447 B) and zero padding. The shared attention fit used 229,376 NewsQA positions, 46,344 trainable parameters and a 691,426-byte public file. The contextual encoder and QA model are shared. The signs convey substantial lexical information. None of the uncompressed controls is eligible for a storage win.

| Method | Write s | Read s | State s | Lexical s | QA s |
|---|---:|---:|---:|---:|---:|
| Field | 300.56 | 500.14 | 38.13 | 79.35 | 382.66 |
| Four direct updates | 241.19 | 481.02 | 22.69 | 79.57 | 378.77 |
| Selector | 1,085.37 | 482.67 | 19.92 | 80.85 | 381.90 |

The common encoder took 9.12 s. Observed process peaks were 1,931,902,976 B for the writer and 1,602,797,568 B for the reader. Peak MLX allocation was 1,431,482,700 B and can overlap process memory. Jobs overlapped on the same host. These timings do not establish service speed.

**Next decision.** Keep the separate 1,792 B comparison unchanged. On the completed panel, split the two nearby edits in the boundary example. A single restoration that changes the span supports a local sensitivity explanation. If neither works alone, test the interaction explicitly. This is diagnostic work on seen answers and cannot enter the primary comparisons.
