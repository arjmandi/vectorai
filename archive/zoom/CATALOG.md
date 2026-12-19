# Find the chapter, then grow a quotation around a word

[Compile a new book without learned weights](REPRODUCE.md#db-write-a-new-book-without-trained-weights) · [How well it worked on 17 books](evidence/PORTABLE.md)

The complete demonstration uses Lewis Carroll's *Alice's Adventures in Wonderland*. The archive supplies exact words and offsets. The search file supplies the statistical chapter weights. Once these are available, a new query can open a continuous passage without the model that read the book.

```sh
python3 -S -m src.catalog search output/alice-planned.vza output/alice.vxl 'wine tea' --words 1 21 39 119
python3 -S -m src.catalog search output/alice-planned.vza output/alice.vxl 'Queen croquet' --whole --words 32 64 128
python3 -S -m src.catalog search output/alice-planned.vza output/alice.vxl 'rabbit watch' --chapter 1 --words 16 32 64
```

`--whole` waits for the entire next block of sentences. Without this option, the reader uses the requested number of whitespace words up to the chapter length. It may show an incomplete clause at either end. Every result identifies a half-open interval of Unicode code points in the source. `start` is included and `end` excluded. Unknown content is reported as no match. A match is a location to read. It does not assert an answer.

## Three storage choices

| File | Extra bytes for *Alice* | What is supplied | Requirements to read |
|---|---:|---|---|
| [Full index](output/alice.vix) | 62,093 | Stems, observed spellings, per-sentence counts and unquantized chapter scales | Standard Python for known spellings |
| [Offline index](output/alice.vxl) | **694** | Spelling equivalence classes and ten bits per chapter, plus header and integrity check | Standard Python for known spellings, rebuild locations at load |
| [Scales alone](output/alice.vxs) | **73** | Ten bits per chapter plus header and integrity check | Installed project dependencies including the shared stemmer, rebuild vocabulary and locations at load |

All require the [71,925-byte book](output/alice-planned.vza). Addresses in RAM and shared software are extra. No archive is downloaded by these commands. To also recognize unfamiliar inflections with a familiar stem, run inside the project environment and omit `-S`.

```sh
python -m src.catalog search output/alice-planned.vza output/alice.vxs 'wine tea' --stem-all --words 21 39 119
python -m src.catalog write output/alice-planned.vza tmp/book.vxl --format offline
```

Choose `--format full` for faster loading or `--format scales` for a minimal addition to the archive. For a book whose chapter boundaries deliberately exclude unlabelled gaps, `--supplied-only` limits search to the supplied ranges while retaining the complete original. A different edition or reading plan invalidates the search file.

## What the tests establish

The [reader experiment](results/catalog_test.csv) used 15 held-out books with at least two labelled chapters, 1,232,884 words and 949 human synopsis queries. All 467 labelled chapters were candidates in their respective books. The measured score weights each book equally, then each chapter within it equally, then each description of that chapter equally. It differs from the percentage of all requests answered correctly.

- On complete descriptions, the installed stemmer reproduced the unquantized chapter scores within `3 × 10⁻¹³`. It chose 833 of 949 correctly (92.86% after weighting). Restricting the reader to spellings seen in that book gave 830 of 949 (91.97%). Truncating prompts to the first 24 words gave 417 and 413 correct. The user-facing search excludes candidates matching only stop classes. The mathematical rank test credits ties fractionally. Accordingly the short-query user-facing rates are lower than the full score matrix's tie-aware ranking.
- Each query variant was read at 12 absolute word caps from one to 1,024 and once at the end of the selected chapter, in both modes. Across four conditions, all **98,696** checks on word counts, exact source slices, nesting and full expansion passed. No human judgement of narrative quality was made. On complete descriptions with the stemmer, planning the 949 regions took 1.46 seconds and opening 11,388 precise views took 0.098 seconds. These are warm, in-process measurements, excluding compilation and offline validation. The timing for planning includes an extra availability check.
- [Real file sizes](results/pocket_test_storage.csv) for the 15 books were 3,728,403 bytes for the archives plus 3,094,725 for complete indexes, 21,367 for offline maps or 1,459 for just the scales. Rebuilding the indexes from the scales took 4.90 seconds vs 2.48 for loading complete indexes. The stemmer had already run for compilation. This is a startup trade-off, not a measurement of cold process launch.
- [Ten-bit stability](results/pocket_test.csv) with the same shared stemmer gave zero changed winners on the 949 full and 949 truncated prompts. The bound certified 946 and 947 respectively. With known spellings only, two truncated winners changed and neither was certified. Confidence refers only to the same selection with exact scales.
- The [matching control](results/normalization_test.csv) with the same term and frequency functions and an ordinary normalization scored 92.28%. The 0.57 point gap (−0.11 to 1.40) is inconclusive. The [difference from full TF-IDF](results/recognition_test_diff.csv) was 3.31 points (1.62 to 5.51). Both comparisons use the synopsis task and the original tie-aware score.

## Why the views are nested

The [compiler](src/catalog.py) computes chapter scores from ordinary counts, chapter prevalence and a learned scale. Within a chosen chapter a heuristic chooses a sentence with distinctive matched words and moderate length. The strongest matching word anchors short views. Other sentences get credit for matching query terms and a smaller credit for salience and proximity. This secondary rule was designed for the demonstration. Its scores are not calibrated probabilities. Each side of the anchor is a separate path. Pool adjacent steps until reward per extra word decreases, and merge both paths by that rate. [Sections 73–74](THEORY.md) prove the interval and quantization bounds. [Tests](tests/test_catalog.py) compare the result with every anchored interval on small instances. [Binary format tests](tests/test_pocket.py) check storage, precision and the optional alias map.

A search for a word that never occurs cannot reliably find a paraphrase. Whole-book causal questions may require separate, distant passages, outside the contiguous family. The [multiple-source study](NOVELHOP.md) measures that problem separately.
