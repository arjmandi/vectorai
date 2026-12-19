# Record the frozen reader's summaries before fitting the search rule

[Question](TAMARIND.md) · [Unmarked inventory](results/tamarind_inputs.csv) · [Exact text duplicates](results/tamarind_overlap.csv)

All six collections passed the unmarked token and position check. Use all 12,445 paragraphs and all 56,563 question rows. The pre-existing lexical inputs retained 2,554,558 wordpieces. At 382 lexical positions, 102 documents lose 6,028 wordpieces. No question was truncated. This check compares candidate addresses on the whole panel even if an individual answer is no longer visible in the retained prefix. The released paragraph remains available to a later independent full reader at its full measured cost.

## Reader pass

Use the original twelve-layer deepset MiniLM SQuAD2 reader, frozen in inference mode. Supply each sequence independently in batches of 16 source paragraphs or 64 questions, length ordered, padded to the next multiple of eight. Include the same leading [CLS] and [SEP] at positions 0 and 15 for every paragraph and start the source at 16 in segment 1. End that segment with a separator. Questions occupy contiguous positions beginning at zero in segment 0, with one leading [CLS] and one trailing [SEP]. Exclude all three or two added symbols from pooling. Keep their effects in full self-attention. Mask every key at padding with a genuine attention mask.

Calculate the two lexical summaries at each requested depth using single precision on the CPU and store in half precision. Let $D$ be the number of paragraphs in this single collection and $f_j$ the number containing at least one occurrence of token $j$ in the retained prefix. The second pool gives each position of type $j$ weight $1/4+\log((D+1)/(f_j+1))$. Normalize by the sum of weights within that sequence. Hold this source-only table fixed for all queries. The absolute token order, lexical IDs and source offsets were checked separately. Neither answer labels nor query history enter the reader.

## Parity

Before the full capture take 16 length-spaced documents and 16 length-spaced questions from fit. Compare the native attention execution with an eager reference, including a direct weighted sum over just the unpadded lexical positions. Run the same batch again. Also run each example alone and change all padded embeddings with the attention mask fixed. Require exact agreement on identical execution, a maximum discrepancy below 0.002 in the single-precision means under all other tests and in the half-precision round trip. Record norms and maximum differences by side, depth and statistic. Fail and investigate a disagreement. Test that changing another example in the batch has no effect on a fixed sequence when its shape and the frequency table are unchanged.

Store only the fitting and selection summaries and the unmarked check representations privately, with hashes. Reopen every file in a new process, verify every value against its recorded digest and independently re-execute the first, central and last original **batch** for each source and query group with exact equality. No comparison clock runs during capture. Charge the real work of both passage and query acquisition before inferring anything about speed.
