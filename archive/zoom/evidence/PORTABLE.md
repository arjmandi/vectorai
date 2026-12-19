# Can someone else compile a book without our checkpoints?

**Yes.** Give the [source-only writer](../src/source_book.py) a manuscript and chapter boundaries. It needs no model download or training texts. It recovered a correct chapter for 822 of 949 full descriptions when it knew the book. A learned index recovered 830. The relative order reversed with the shortest queries. Selecting useful summary passages remained harder for the source-only writer.

[Initial plan](../PORTABLE.md) · [Correction to the reader call](../PORTABLE-VIEWS.md) · [Derivation](../THEORY.md#399-a-book-writer-that-needs-only-the-source) · [Build and read](../REPRODUCE.md#db-write-a-new-book-without-trained-weights) · [Earlier book study](BOOKS.md)

## Reading *Alice* locally

After the CPU installation, run these commands inside `zoom`.

```sh
python -m src.atlas write tmp/alice-source.vza --alice --writer source --promise
python -m src.catalog write tmp/alice-source.vza tmp/alice-source.vxl --format offline
python3 -S -m src.catalog search tmp/alice-source.vza tmp/alice-source.vxl "wine tea" --words 1 21 39 119
```

The last command requires only Python and the two files. For all [four example books](../results/portable_public.csv) the [64 requested views](../results/portable_public_views.csv) retained the earlier addresses and each quotation matched the original Unicode text. Those checks establish where the words came from. A one-word answer can omit the point of a conversation.

## Where the equation helps

A sentence receives an initial score for its similarity to the rest of the book. The equation spreads evidence through shared words and within-chapter neighbors until the update stabilizes. Factorizing the connection through a word list avoids building every pair of sentences. The book then receives an order of excerpts that keeps related material together and anticipates narrower limits on each chapter.

The control removes the propagation but keeps the initial similarities, local coherence, coverage rewards, word limits and planning rule. Both use a separate simple lexical chapter score. Changing the diffusion has no effect on which chapter that search selects. The learned alternative uses its own predictors for both tasks.

| Same evaluation inputs | Source | No diffusion | Learned | Source minus learned, points |
|---|---:|---:|---:|---:|
| Full chapter description | 90.54% | 90.54% | 91.97% | −1.43 [−3.48, −0.06] |
| First 24 words | 54.02% | 54.02% | 51.68% | +2.34 [0.55, 4.26] |
| Book overview, mean ROUGE-L | 12.14 | 12.08 | 14.32 | −2.18 [−3.12, −1.18] |
| Chapter overview, mean ROUGE-L | 12.08 | 12.06 | 13.93 | −1.84 [−2.32, −1.41] |

[Results](../results/portable_test_score.csv) · [Lookup by chapter](../results/portable_test_lookup.csv) · [Every budget](../results/portable_test_views.csv)

Each title has equal weight. Within each title weight chapters equally and average over descriptions per chapter. The book test comprises 17 volumes. Fifteen have 467 aligned chapters in total. For 24-word requests the source rule returned 426 correct first choices versus 412 for the trained rule. All scores use the offline index and words known from the edition. The full descriptions come from human-written synopses in the earlier BookSum panel. They contain far more information than many ordinary questions. The intervals are individual 95% resamples of titles. This is a follow-up on previously studied books.

The overview comparison averages word limits of 256, 640 and 1,024 at the book level and 64, 144 and 256 within a chapter. Propagation alone added **0.06 ROUGE-L points** at book level [−0.12, 0.24] and **0.03 points** in chapters [−0.04, 0.11]. These results give no clear evidence of a benefit from the diffusion here. The numerical guarantee concerns the score, while this test asks whether the words match independent summaries.

## What must remain on disk?

For the [17 books](../results/portable_test_storage.csv), the 1,757,945 source words occupied 9,906,641 bytes before compression and 3,780,155 with ordinary zlib. The complete source-only archive including reading plans took **4,999,432 bytes**, with **21,367 additional bytes** for offline lookup across the 15 searchable books. It reconstructs the vocabulary and postings during loading. The trained alternative used 5,212,363 archive bytes plus the same total search-file size and 1,519,733 bytes of shared predictors. The numerical source solver stopped within 33 iterations, with its largest estimated maximum error below 0.000001. Times in this table include other activity on the machine. They are unsuitable for comparing speed.

## The chapter guarantee needs a limit at read time

An early run asked for a protected order, then opened it without applying the chapter limit. The verification failed on book 1756. Its four chapters can hold at most 576 displayed words together at the middle level. The order alone exposed 617. The [corrected verification](../PORTABLE-VIEWS.md) explicitly requested that each supplied chapter be able to retain what had appeared earlier. It returned 576, withholding 41 words. The same constraint withheld 47 in the control and 62 in the learned version. All other book views already fit. In the complete rerun, all 1,401 chapter views for each writer retained the corresponding book excerpts and fit their limits. An arbitrary tighter focus chosen *after* reading can still force an overrun.
