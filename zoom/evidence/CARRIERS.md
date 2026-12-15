# Can we supply the rare words that a book reader needs?

**The new record found evidence in three choices for exactly as many questions as the uncompressed reader, 322 out of 406. The answers changed.** It lost 14 hits and gained 14 others. With eight choices, it recovered all the marked passages 139 times, one fewer than the original. Eight requests became complete and nine lost evidence. The score approximation and address retention missed both targets.

[Carrier construction](../CARRIERS.md) · [Frozen choices](../CARRIERS-FIT.md) · [Earlier reader](COMPASS.md) · [Proofs](../THEORY.md#417-what-is-lost-by-replacing-words-with-their-typical-responses) · [Rebuild](../REPRODUCE.md#dh-give-the-encoder-every-word-in-the-vocabulary)

## A table with an entry for every possible query word

The earlier shared dictionary had seen 5,942 of the encoder's 30,522 WordPiece codes in two calibration books. The other words accounted for [37.52% to 42.41%](../results/carriers_coverage.csv) of the weighted questions in four longer novels. We used the original encoder to give each code eight different contexts in the calibration books. Each context was a block of text with eight words replaced, one in each group of eight positions. Some sequences could never be produced by normal tokenization. We needed a response at a position, without requesting grammatical sentences.

Across types, the length of the average of eight unit responses was **0.965**. At a length of one they would have been identical. We also supplied the token by itself. We compared the alternatives separately, charging one table for the entire four-title deployment. Each word retained 384 values in binary16.

We chose a rule using 72 earlier questions from *Alice* and *Oz* without using their reference answers. All 508 rules were rated by the addresses and scores they shared with the contextual reader on those questions. We chose the winner of each family by overlap minus a quarter of the error, averaged over both books. This criterion rewards the top of the ranking more heavily than the original criterion did.

The selected rule mixed the calibration occurrences with the eight inserted examples, keeping the resulting vector's actual length. It preserved the first derivative before truncation and learned a scalar adjustment for each paragraph from 2,048 directions. Half came from the book being prepared. Each of the leading eight paragraphs per direction received 32 times the weight of the rest. No question from that book was used in fitting the packet. We had prior results on the same panel, so this is exploratory.

[All development scores](../results/carriers_dev.csv) · [Choices](../results/carriers_pick.csv) · [Lengths of the tables](../results/carriers_tables.csv)

## Which change mattered?

| Deployed alternative | Centered error | Same at 8 | Any mark at 3 | All marks at 8 |
|---|---:|---:|---:|---:|
| Original contextual V | 0% | 100% | 79.31% | 34.48% |
| Earlier compact choice | 18.38% | 68.13% | 73.15% | 30.30% |
| New single vector | 35.06% | 23.83% | 21.18% | 8.37% |
| New maximum | 33.05% | 56.99% | 68.23% | 28.33% |
| **New selected rule** | **23.32%** | **70.57%** | **79.31%** | **34.24%** |
| Same settings, former table | 25.93% | 66.72% | 77.09% | 31.53% |
| Same settings, ordinary directions only | 24.93% | 67.64% | 79.06% | 33.25% |
| Best ordinary or analytic rule on development | 31.48% | 75.86% | 77.83% | 32.76% |
| Earlier analytic slope | 28.92% | 75.31% | 78.82% | 32.76% |

Changing only the table improved retention by 3.85 points at the selected settings. Changing only the directions improved retention by 2.92 points. But when we allowed competing methods to choose their own settings, **a simple slope correction retained 5.30 more points** [3.33, 7.33] than the winner using book-specific directions. That correction used four bits and the new table. The main and book-specific selectors chose the same record.

The selected rule gained 2.43 retention points [0.23, 4.68] against our first compact choice while worsening numerical error by 4.94 [4.31, 5.57]. Compared with the selected maximum it gained 13.58 [11.58, 15.58] in retention and cut error by 9.73 [8.78, 10.70]. Against the earlier slope rule the retention change was −4.74 [−6.56, −2.89] and numerical error fell 5.61 [4.63, 6.51].

Against full contextual V the hit difference was zero [−3.69, 3.69] and the completion difference was −0.25 [−3.20, 2.71] percentage points. **A loss of more than one point is still possible.** Intervals resample questions 20,000 times within four fixed titles, adjusting for nine comparisons. Individual changes to the chosen settings are descriptive. All comparisons involved the same questions. The 105 questions requiring four paragraphs still yielded just **one complete set** at eight for the selected rule. It showed 773 words on average at eight across all questions, versus 747 for the original.

[Question-weighted results](../results/carriers_scores.csv) · [Paired uncertainty](../results/carriers_pairs.csv) · [All measured reads](../results/carriers_reads.csv)

## What if we change only the word table?

Keep the same eight-bit slope or match the slope and average curvature, with no practice queries. The analytic slope retained 69.77% with isolated words, 75.31% using the previous regressed table and **77.46%** by replacing just the missing types with normalized averages of responses in context. The slope and curvature match with the selected average table had 73.21% retention and recovered all evidence on **149 questions**. We did not select that rule on the earlier books. Its 36.70% completion rate is still below the 40.15% of the [earlier trained reranker](BEARINGS.md), and the word counts differ.

## Where did the cost move?

The [additional encoder passes](../results/carriers_encoding.csv) covered 2,106,414 token positions including special tokens and took 313.50 seconds. The [development searches](../results/carriers_dev_time.csv) took 58.96 seconds after dictionary setup. The [four compilation runs](../results/carriers_write.csv) together took 82.08 seconds for all selected alternatives, sharing 3,072 different probe **slots** per book, with 1,024 book-specific positions. Some normalized directions may be equal. These are component times on one CPU thread under concurrent load. Prior book projection and fresh question encoding are additional costs.

The [selected records](../results/carriers_ready.csv) total 1,556,141 bytes. One shared table and basis adds 24,621,290 bytes. The factor of 265.12 relative to the V arrays becomes **15.76** when counting the shared cost once. The original source, query encoder and reader program are separate. One can retain a lookup function without retaining exact text.

The 16-bit choice left 376 and 280 correction coordinates in the two development books. It could buy only **48, 40, 40 and 56** in the longer books. Our [follow-up](../WIDTHS.md) chose each setting using its actual width and tested whether correcting the error introduced by rounding protects more addresses.
