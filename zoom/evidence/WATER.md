# Can we know which passages are safe to skip?

**Yes for a specified score.** On 406 questions across four novels the reader fully opened **12,165 out of 886,946** candidate passages, 1.37%. Every set of eight addresses and every order matched the full read. Even after paying for a first pass over all distinct word and paragraph pairs and 15.75 million visits to posting lists, the selected method used 7.55% of the counted passage interactions. The large arithmetic reduction translated to a **1.17×** advantage over an optimized full scan in the timing pilot. A looser bound reached **1.60×**. Creating the numeric input cost more than any of these search paths.

[First question and proof](../WATER.md) · [Finite search](../WATER-LIVE.md) · [Rounding proof](../THEORY.md#422-bound-an-entire-passage-from-a-weighted-total-and-partial-matches) · [Frozen timing plan](../STREAM.md) · [Book records](WIDTHS.md)

## A good bound can be a bad answer

Each question word gives the paragraph a positive score, averaged over that paragraph's words. The reader wants the weighted mean of their **logs**. We can bound it above by taking the log of their weighted mean. The latter needs only one number per vocabulary entry and a cheap pass over paragraphs. But suppose a passage is almost entirely a match for the name and a poor match for the action. The mean is high. A reader expecting a name and an action should prefer a more balanced match.

The index locates paragraphs containing a few of the strongest matching word types. That reveals how much of a high total is already committed to the name. Ask how evenly we could possibly spread the rest. The most favorable allocation leaves every sufficiently large known contribution alone and shares the rest at a common level. This is the water-filling solution. No tighter bound follows from those totals and lower limits alone. The bound is still optimistic.

Returning just the eight best bounds gave the entire required **set of eight direct addresses on 26 of 406 questions**. This compares with a full evaluation of the same score. It does not involve the benchmark evidence labels. The reader must still check the surviving passages. It stops only when the highest remaining upper bound cannot replace the eighth verified answer. A close result makes it read further.

## What was measured?

The [diagnostic](../results/water_scores.csv) tested 18 options for each of two question representations. The choice was normalization by the mean exponential response across **all occurrences** of each book, then revealing four strong types per query position. The diagnostic used the threshold from the completed search and a small empirical tolerance. The [live program](../native/water.cpp) found the threshold as it ran. It represented the weights as exact multiples of one in $2^{40}$ and used a conservative error allowance. A separate audit compared every bound to each complete score and checked every skip.

| Contextual questions | Reopened passages | Posting visits | Interaction share | Including type products |
|---|---:|---:|---:|---:|
| Full scan | 886,946 | 0 | 100% | 100% |
| Mean only | 55,519 | 0 | 12.80% | 18.95% |
| One type | 20,614 | 4,287,085 | 7.70% | 14.22% |
| **Four types** | **12,165** | **15,746,454** | **7.55%** | **14.07%** |

The four-type method used 38,017,712 aggregate pair visits, 15,746,454 posting visits and 23,535,471 interactions on reopened passages. The sum is **77,299,637** compared with 1,024,501,951. The live reader reopened one more paragraph than the simulation. Both sides also needed 77,805,605 products between a 384-coordinate query vector and a dictionary vector. Counting each as one operation understates its cost. Index building, allocation, sorting, tokenization and execution of the encoder are outside these work ratios.

Across the four volumes the native count and posting arrays occupied 3,144,628 bytes on top of the original packed records. Keeping a separate unpacked binary64 type table, transform and correction matrix for each would use another 105.92 MB. A stored record and its working memory are different costs. [Storage per title](../results/water_pilot_storage.csv)

**Accuracy.** In both contextual and table-only modes the finite reader preserved all eight addresses in order compared with the earlier reader. The largest absolute score change was below $1.54\cdot10^{-12}$. With table-only queries the four-type method opened 17,806 passages and spent 8.58% of the interactions. For each of the 812 searches the conservative error bounds certified the top **set** for the real formula on the supplied finite inputs. They certified the exact order for 811. Even in the one close case, the computed finite order matched the exhaustive implementation. The certificate concerns the numerical operation. A missing piece of evidence can still be missing. [Live audit](../results/water_pilot_audit.csv)

## Why did opening fewer passages take longer?

| Method on the four familiar titles | Fully opened | Selection time | Relative to best full scan |
|---|---:|---:|---:|
| Direct, paragraph by paragraph | 100.00% | 5.291 s | 0.36× |
| Direct, eight terms in parallel | 100.00% | 1.891 s | 1.00× |
| Four types with posting lists | 1.69% | 1.623 s | 1.17× |
| One mean and a priority queue | 8.17% | 1.217 s | 1.55× |
| **One mean, initial eight, then one pass** | **8.26%** | **1.179 s** | **1.60×** |

This timing pilot combines both input modes and two passes, 1,624 calls per method. Of 18 alternatives, the winner avoided building a heap of every paragraph. It evaluated the eight highest bounds first, then checked all others against an improving threshold. The more selective method paid for lists, floors and sorting. Unrolling a full read cut its cost by almost two thirds. All **29,232 returns** agreed on the score bits and addresses. Other training jobs were active. The exact timing order among near neighbors could change.

The common preparation of type responses and offsets took **8.547 seconds** over the same requests. Adding that on both sides leaves a **1.07×** ratio for the fastest adaptive method, even before encoding the question. The pilot selected the comparators for a [second timing from raw strings](../STREAM-CLOCK.md). It did not establish the repeated inference target.

[All pilot choices and times](../results/stream_times.csv) · [Faster implementations](../native/stream.cpp) · [Reproduction](../REPRODUCE.md#dk-verify-the-live-search-against-every-full-score)

## Does the numerical result transfer to 16 larger editions?

Yes. The [live exhaustive audit](../results/water_long_audit.csv) compared 8,325,122 passage scores for each representation. **Every finite order and score matched the full scan**, for each of the three methods on both sets of 1,547 questions. The earlier saved top eight addresses from the unmodified reader also matched in order for every question. We certified the real score's top set in all 3,094 cases and its order in 3,090. Four contextual requests contained too small a gap for the order check.

| Contextual questions | Fully opened | Share of passages | Interaction share | Including type products |
|---|---:|---:|---:|---:|
| Full scan | 8,325,122 | 100% | 100% | 100% |
| Mean only | 493,435 | 5.93% | 10.79% | 14.56% |
| One type | 112,966 | 1.36% | **5.88%** | **9.86%** |
| **Four types, chosen earlier** | **57,563** | **0.69%** | 6.13% | 10.10% |

The chosen method used 623,620,160 interactions versus **10,174,847,649** in a complete pass. It also formed 448,984,265 vector products, the same as the direct method. The one-type alternative spent less overall while inspecting more paragraphs. Table-only queries also met the half-work target, at 6.51% or 10.46% including type products. [Index sizes](../results/water_long_storage.csv) · [Individual checks](../results/water_long_visits.csv) · [Does the score recover evidence?](SHELVES.md)
