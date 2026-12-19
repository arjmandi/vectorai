# Can you read back the words?

**Exploratory results on all 84,765 wordpieces.** The most consequential limit on exact semantic zoom here appears before compression. Even the uncompressed 384-channel state with the stronger diagnostic head reproduces just **6 of 1,063 complete passages**. A field that reconstructed these states perfectly would still need a better reader or a different target to recover exact source wording.

## What reached the reader

The two books are *Alice's Adventures in Wonderland* and *The Wonderful Wizard of Oz*. Their MiniLM states contain contextual information from their original passages, with a limit of 96 wordpieces per passage. Flattening the positions preserves order. It does not retrospectively give the encoder whole-book context. These are familiar books from earlier work. The training-only axes and readout come from *The Call of the Wild* and *Through the Looking-Glass*. The main experiment uses a 24-channel projection chosen to retain information about word identity on the training titles. Its discriminant can only output vocabulary types it has seen, so it cannot produce the correct answer at 4,744 positions. The evaluator counts these positions as errors.

For compressed methods the same two caps, 11,802 and 16,605 bytes including headers, correspond to 8% of the normalized source text. The rates are 2.61 and 2.74 bits per wordpiece before accounting for overhead. The 24-channel public projection costs 77,308 bytes and the common word classifier 3,052,328 bytes. Extra priors are charged separately. These small records already depend on an installation substantially larger than the books.

| Input or record | Correct wordpieces | Accuracy | Negative markers correct out of 785 | Extra negative markers |
|---|---:|---:|---:|---:|
| Uncompressed 384 channels, diagnostic head | 72,098 | 85.06% | 717 | 14 |
| Uncompressed 24 channels | 65,725 | 77.54% | 489 | 50 |
| Original coupled equation | 12 | 0.014% | 0 | 0 |
| Interaction coefficients | 4,535 | 5.35% | 0 | 0 |
| Matched direct coefficients | 11,685 | 13.79% | 17 | 67 |
| Variable-length static quantizer | 17,198 | 20.29% | 203 | 313 |
| Always predict the most frequent training type | 5,121 | 6.04% | 0 | 0 |

All 24-channel rows produced **zero** complete passages. The interaction equation trails the comparable direct model by 8.44 percentage points [8.21, 8.69] and the variable-length quantizer by 14.94 points [14.39, 15.49]. These descriptive 95% intervals resample chapters within the two titles. Seven lexical markers are checked, including *not*, *no* and *never*. A correct token alone is insufficient to identify the scope of a denial. Even that weaker check fails frequently.

[Target and protocol](WORDS.md) · [Controls](WORDS-STATIC.md) · [Scores](results/lexical-scores.csv) · [Paired uncertainty](results/lexical-comparisons.csv) · [Record costs](results/lexical-records.csv)

## Was the readout responsible?

Partly. A [calibration test](WORD-READOUT.md) refitted the word predictor on reconstructed states from training books only. With the identical held records, a ridge predictor raised the interaction equation to 15.52% and the direct model to 21.43%. It also raised the quantizer to 23.30%. All three ridge models missed every negative marker. The score gain therefore does not meet the safety requirement for semantic zoom.

The dynamic output contains information about location. In a separate diagnostic we gave the **evaluator** two true states half a book apart and the two corresponding reconstructed states. A distance check assigned the two to the correct order 92.22% of the time on Alice and 92.16% on Oz. Without those supplied alternatives, the original decoder recovered only 5.35% of the wordpieces across both books. The diagnostic has a much easier question and cannot establish precise reconstruction.

[Head costs](results/readout-readers.csv) · [Scores](results/readout-scores.csv) · [Alternatives and intervals](results/readout-comparisons.csv) · [Alignment](results/readout-alignment.csv)

## Are contextual embeddings smooth over position?

The first 1% of position frequencies in an ordered cosine basis accounts for 10.56% of the centered hidden-state energy in Alice and 10.94% in Oz. The expectation under random permutation is about 1%. That is real low-frequency structure. To recover 90% of the centered energy with this ordered basis takes 87.18% and 86.94% of the modes, respectively. A coarse representation can retain the slowly varying component while losing most of the fine detail needed for words.

This is a bound for one ordered linear approximation. A nonlinear model might exploit repetition, syntax or nonlocal structure more effectively. No conversion of embedding energy to percentage of human meaning is justified. The [full-dimensional control](FRAME.md) evaluates a separate 64-channel frame and scores the reconstructed states back in all 384 dimensions.

[Derivation](POSITION.md) · [Spectrum](results/position.csv) · [Curves](results/position-curves.csv) · [Type and context variation](results/position-types.csv)
