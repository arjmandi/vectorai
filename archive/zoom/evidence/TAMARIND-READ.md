# Can we measure a search representation inside the answer reader?

[Problem](../TAMARIND.md) · [Unmarked protocol](../TAMARIND-READ.md) · [Earlier approach](SERVICE.md#6-can-three-interaction-layers-replace-most-of-a-fresh-answer-pass) · [Search test](../TAMARIND-SEARCH.md)

The earlier reader predicted joint answer states from retrieval embeddings. Here the answer model processes questions and paragraphs separately. At the requested depth, its contextual vectors can supply a cheap search key. Whether that key can find the right paragraphs is a separate empirical question. The test here checks that both kinds of summaries come from the specified words.

## What was recorded?

| Original rows | Count | Lexical tokens | Active positions | Positions with padding | Archived bytes |
|---|---:|---:|---:|---:|---:|
| Paragraph | 12,445 | 1,860,916 | 1,898,251 | 1,958,760 | 95,578,368 |
| Question | 56,563 | 693,642 | 806,768 | 1,017,488 | 434,404,608 |

These are all 288 articles across four fitting, one development and one comparison block. The [input checks](../results/tamarind_inputs.csv) verified every retained token and character offset. At the historical wordpiece limit, 102 paragraphs lose a combined 6,028 wordpieces. Keep those paragraphs and associated questions in the comparison. None of the questions were truncated.

There were [no exact title, paragraph or question overlaps](../results/tamarind_overlap.csv) between development, comparison and the fitting blocks. The comparison block has 9,498 rows and 9,476 different question strings. The full experiment keeps them all. Three question-string overlaps across fitting blocks and repeats within individual blocks were also retained. No result here rules out exposure in pretraining.

Each sequence is processed independently with a real mask. For each of five depths the [record](../results/tamarind_record.csv) contains a mean of lexical tokens and another weighted by how rarely each token occurs across the paragraphs of that same collection. Both exclude separators and all padding. The 529,982,976 bytes include research measurements on all questions. In an actual service a fresh question would have to be encoded on arrival. It would also have to pay for any lower-layer token states a later answer pass needs. The shared CPU diagnostic time cannot stand in for service timing.

## Can one example change a neighbor's features?

On [16 paragraphs and 16 questions](../results/tamarind_pilot.csv) we changed the other sequences while preserving shape, then changed the embeddings under padding. The primary summaries stayed identical in both tests. Repetition gave identical values. Against the separate attention implementation with an explicit lexical average the largest difference was $1.60\times10^{-6}$. The largest difference from separate single-example execution was below $10^{-6}$. Half-precision storage changed a coordinate by at most 0.000974 in this pilot. It can still change a close rank.

All 12 archives were reopened, and a fresh process [recomputed three batches per archive](../results/tamarind_audit.csv). All 36 first, central and final batch checks agreed exactly in half precision and repeated a second time. This covers the archived statistics and selected batch executions. It does not certify every future device or batch layout.
