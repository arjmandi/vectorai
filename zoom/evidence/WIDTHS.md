# Can we keep the passage function as books get longer?

**The reader reached both numerical point targets for the first time on these four books.** It retained **80.70%** of the eight leading addresses with **13.75%** centered score error. The original and compact functions both supplied all required evidence for **140 of 406 questions**. This conceals six gains and six losses. The adjusted interval still permits a completion loss greater than one percentage point.

[Before testing](../WIDTHS.md) · [Earlier dictionary result](CARRIERS.md) · [Error and storage derivation](../THEORY.md#419-a-different-book-size-changes-the-meaning-of-a-bit-choice) · [Rebuild](../REPRODUCE.md#di-select-precision-at-the-width-a-long-book-can-afford)

## What changed?

The earlier 16-bit choice could represent each paragraph with 280 to 376 numbers on the two short books. On the four evaluation books, with more paragraphs sharing the same budget, it could buy only 40 to 56. This is a case where increasing precision per coordinate actually removes useful information.

We measured how many numbers each bit depth would buy in each book, before seeing its questions in this test. Then we made the reader practice with exactly that many numbers on the two short development titles. **Just changing precision** reduced error by 5.05 points [4.62, 5.51] and added 5.26 points [4.06, 6.48] of retention against the earlier choice. The four settings changed to eight, four, four and eight bits, in title order below.

We also changed the fit. First preserve the part of the mean shift that can be stored, then fit a small correction. Round the vector and its lexical weight. Use their actual rounded values to set a constant offset that removes as much of the average error on practice probes as the format permits. One can [derive this last step directly](../THEORY.md#421-correct-the-bias-after-rounding-the-other-terms). We tried identical options for a maximum instead of the finite-strength operation.

| Title | Positions in the source | Coordinates at 16 bits | New coordinates at 4 bits | Error | Retention |
|---|---:|---:|---:|---:|---:|
| *Sense and Sensibility* | 152,136 | 48 | 208 | 12.48% | 83.65% |
| *The Adventures of Sherlock Holmes* | 133,888 | 40 | 160 | 14.02% | 80.76% |
| *This Side of Paradise* | 114,099 | 40 | 160 | 13.80% | 78.08% |
| *Anne of Green Gables* | 137,073 | 56 | 232 | 15.50% | 79.38% |

The expanded method chose four-bit corrections for all books. The first kept a lexical weight of one. The others fitted a weight per paragraph. Every choice used a ridge penalty of one. **Two of four books** met the retention target individually. The pooled result is question weighted.

[Affordable widths](../results/widths_geometry.csv) · [All development trials](../results/widths_dev.csv) · [Settings chosen](../results/widths_pick.csv) · [Actual records](../results/widths_ready.csv)

## Were the results better because of the correction, the precision or both?

| Rule | Centered error | Same at 8 | Any mark at 3 | All marks at 8 | Words at 8 |
|---|---:|---:|---:|---:|---:|
| Full contextual V | 0% | 100% | 322 | 140 | 747 |
| Previous weighted fit, 16 bits | 23.32% | 70.57% | 322 | 139 | 773 |
| Change its precision only | 18.27% | 75.83% | 324 | 135 | 748 |
| Expanded fit chosen at the short books' widths | 14.88% | 78.73% | 327 | 145 | 771 |
| **Expanded fit chosen at each actual width** | **13.75%** | **80.70%** | **319** | **140** | **765** |
| Select without fitting an extra vector | 18.77% | 79.00% | 329 | 142 | 770 |
| Drop the chosen intercept | 25.36% | 77.34% | 316 | 137 | 721 |
| Equally tuned maximum | 20.36% | 67.12% | 308 | 132 | 770 |

The matched rule improved retention by **1.97 points [0.77, 3.17]** over selecting the same menu at the usual short-book widths. Error fell by **1.13 [0.91, 1.36]**. Against the matched maximum the gains were **13.58 [11.79, 15.38]** in retention and **6.60 [6.29, 6.93]** in error reduction. The no-intercept control removes the whole constant term. It cannot isolate how much of that term was due to quantization alone.

The stronger numerical result does not imply a stronger answer. The unmatched rule happened to deliver five more complete sets. Against full V the primary method gained nine hits and lost twelve at three choices, a difference of −0.74 points [−3.69, 2.22]. The completion change was **0.00 [−2.22, 2.22]**. It did not establish the one-point condition. On the 105 four-source questions it still completed only **one** at eight. The earlier trained reranker delivered 163 complete sets overall with a different word cost.

All intervals use 20,000 paired within-book question resamples with adjustment for eight comparisons. The number of books, prior experiments and selected function limit interpretation. We selected settings by numerical fidelity to the V reader on 72 questions from two other books. None of the four evaluation books' new responses changed its own configuration.

[Grades](../results/widths_scores.csv) · [Paired uncertainty](../results/widths_pairs.csv) · [Read costs](../results/widths_reads.csv)

## How much did this store and compute?

Each selected record used 390,332 to 397,590 bytes. Together they occupy 1,578,385 bytes. With the shared table and basis the total is **26,199,675 bytes**, versus 412,566,528 for the four V arrays. This factor of **15.75** is for a specified retrieval function. The original text and question encoder remain separate. The reader never projects an original book again.

The [development study](../results/widths_dev_time.csv) evaluated 840 settings across two books in 25.83 seconds. The [four production searches](../results/widths_write.csv) repeated the earlier fit and the selected alternatives in 52.39 seconds with question-independent directions. These times came from a single CPU thread under shared load, after book projection and dictionary training. They do not measure a speedup for new questions.

The next test [moves to the remaining sixteen books](../SHELVES.md) at a rate of three bytes per source position. The question is whether this survives 4.29 million more words while still finding evidence.
