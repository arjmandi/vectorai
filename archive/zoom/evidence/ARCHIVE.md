# Can we keep a queryable record after discarding the writer?

**For one exact family of requests, yes.** Keep the text, identify the edition, and name one of 34 properties. The proposed answer, its character interval, the containing sentence and the full source remain available. On 45,940 articles all **1,561,960** addresses survived decoding. A new index added **8.99%** to the size of the searchable source. Its best compact competitor added 13.63%. The smaller index costs more CPU time to read. A table containing just the highest scoring phrase cannot explain a second answer or decide whether the first one was warranted.

[Original plan](../FLOWS-ARCHIVE.md) · [Follow-up design](../FLOWS-REUSE.md) · [Derivation, §§325–327](../THEORY.md#327-make-the-field-index-depend-on-what-the-article-actually-says) · [Reproduction](../REPRODUCE.md)

## 1. Try it without any model

These commands use only the Python standard library, from the `zoom` directory. The [small book](../output/credits.vfi) contains 16 original fictional records and 544 saved locations, compiled by the trained four-layer flow. Listing the titles gives separate digests for two revisions of *Blue Orchard*. A title alone cannot distinguish them.

```sh
python3 -S -m src.fact_compact output/credits.vfi titles
python3 -S -m src.fact_card output/credits.vfi "Dune Station" director
python3 -S -m src.fact_card output/credits.vfi "Arrow Lake" director --view source
python3 -S -m src.fact_compact output/credits.vfi open "Moon Cable" director --view source
```

*Dune Station* names Nira Vale twice, as both producer and director. The writer points to the second occurrence for the director, characters 55 to 63 inclusive. In *Arrow Lake*, the film was **not** directed by Nira Vale. The same writer proposes her name. A narrow, explicit grammar withholds it. A later correction in *Moon Cable* changes the director, but the writer still points to the first sentence.

On the [16 cases](../results/fact_fixture.csv) the network gave 15 proposals. Eight matched one of the prepared occurrences. The exact requested set including correct abstentions was recovered in 8 of 16. Requiring agreement with the grammar showed seven single credits, all matching. It passed 13 of the 16 complete tests including six abstentions. It missed a correction, a double credit and an unusual wording. The grammar alone gave precisely the same result. We designed both the grammar and these cases. They test behavior under changes. They cannot estimate general accuracy.

## 2. What the model did before it was discarded

For the [April collection](TWOWIKI.md) the [compiler](../experiments/fact_book.py) took all ten supplied articles for each of 10,000 questions, including distractors. Deduplication by full title and article left 45,940 different records. No question text, evidence label or route influenced the choice of a phrase inside the article. The writer saw **4,878,152** tokens in total, before padding. The [initial pass](../results/fact_apr_dev_archive_write.csv) took 26.99 seconds in a separate run under load. It paid for tokenization, the neural writer and finding the best valid span. It did not pay for training, a natural-language query router or the separate storage experiments.

The two binary32 scores per property per position would occupy 1,326,857,344 bytes before compression. We did not store that whole array. It carries information discarded by the index. The address vector uses 12,495,680 bytes before compression in the direct 64-bit representation. The text body can be compressed separately in large blocks to 7,833,305 bytes. For a fair comparison we charge **12,280,315 bytes** for the same directly searchable text archive, including a directory with each content digest and blocks of eight articles. The result is sensitive to that choice.

## 3. Where the savings came from

[First trial](../results/fact_apr_dev_archive.csv). Putting addresses into the same compressed blocks as the text took 15,581,741 bytes with ordinary 64-bit locations, 15,536,497 with fixed widths inside each article, and 15,909,343 with an optimal fixed length for all possible vectors. Mixing the digits disrupted repeated byte patterns. Smaller uncompressed codes made the final archive **larger** in the last case.

[Second trial](../results/fact_apr_dev_side.csv). The unchanged text is now paired with an independent file that can be sought in blocks of 64 articles. Count encoding tables, ordering, offsets, padding and integrity checks. Measurements of 10,000 random probes take the median of [three rotated passes](../results/fact_apr_dev_side_read.csv). The probes select an article and a property uniformly and return its location and literal phrase. They have no question interpretation step. Timings are descriptive for these Python implementations under concurrent work.

| Additional file | Extra bytes | Over text | 10,000 lookups |
|---|---:|---:|---:|
| Direct 64-bit addresses | 2,759,601 | 22.47% | 1.19 s |
| Fixed width within article | 2,587,263 | 21.07% | 1.04 s |
| Joint fixed width | 2,803,085 | 22.83% | 1.00 s |
| One copy of each unique address | 1,745,119 | 14.21% | **0.97 s** |
| References and word boundaries with no fitting | 1,674,229 | 13.63% | 1.91 s |
| References and word boundaries with fitted prefix codes | **1,103,588** | **8.99%** | 1.58 s |

Opening the compact pair took 17 ms including checking the source digest. Looking up just a title from the text archive took 0.54 seconds for the same probes. The earlier, single-file bit-packed implementation took 0.77 seconds on its own run. This is a storage result. A fast in-memory table or a direct reader with the same index can already serve the saved replies.

There were only **498,673** distinct within-article locations across 1,561,960 slots. Give each property a short code for reusing an earlier answer. For a new answer, exploit likely word starts and the number of word endings to the right, with a precise escape for every other case. [749 bytes of code lengths](../src/fact_symbols.py) were fitted on 1,702 articles in training control. The fit took 0.13 seconds. The extra encoding and storage took 2.98 seconds. Loading the first archive, creating the text file and verifying all addresses are separate. On the 45,288 articles absent from this fitting pool the compact index added 1,088,691 bytes on 12,131,547, or **8.97%**. The 652 articles in common are retained in the primary result.

**What was lost?** The model selected a location for every one of the 1,561,960 requests. Many articles have no reason to say anything about most of the roles. The index preserves what this model would choose in that situation. To support confidence, disagreement, missing facts, several objects and future question types requires a different interface and a new bill. A direct predictor of identical answers earns the same compression benefit.
