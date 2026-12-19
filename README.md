# Vectorai

**Could a reader ask a whole book a question, then choose how much detail to recover?** Vectorai explores whether a differential equation can represent a document and whether a second AI model can generate a gradient field that makes the document useful at several levels of detail.

[Ten potential applications](APPLICATIONS.md) · [Book study](bookfield/README.md) · [Mathematical model](bookfield/THEORY.md) · [Original design sketch](resources/book-field-design.png)

[Five design questions](zoom/DESIGN.md) · [Research checkpoint](zoom/DECISION.md) · [Detailed results](zoom/STATUS.md) · [Offline reader](zoom/output/Vectorai-Zoom.html) · [Explore a learned field](zoom/output/Vectorai-Field.html) · [Try your own sentence](zoom/output/Vectorai-Quotations.html) · [Test all sixteen views](zoom/output/Vectorai-Passages.html) · [Short PDF](zoom/output/pdf/Vectorai-Checkpoint.pdf) · [Full research PDF](zoom/output/pdf/Vectorai-Research.pdf)

[Latest comparisons](zoom/LATEST.md) · [Acceptance tests](zoom/GOALS-UPDATE.md) · [Open research questions](zoom/GAPS.md)

## Should we continue?

[Decision review](REVIEW.md) · [Illustrated review](zoom/output/pdf/Vectorai-Review.pdf) · [Why the book equation missed](bookfield/ATTRIBUTION-RESULTS.md) · [When the projects diverged](zoom/evidence/HISTORY-TRACE.md) · [Retrospective checks](zoom/evidence/LINEAGE.md)

The book study produced a real compact attention response. Direct evaluation of those same coefficients was faster and more accurate than the generated solver. In the [four-book transfer](zoom/evidence/RESPONSE-AUDIT.md), the best compact response ranking found a marked passage in the first three for seven of 406 questions. [Restoring all the original keys and values](zoom/evidence/RESPONSE-FULL.md) gave four. A hidden-state average at identical address precision succeeded 231 times. The [stronger nonlinear reader](zoom/evidence/BOOK-ROOTS.md) found support on 447 of 1,953 questions across 20 books versus 1,047 by direct similarity on the same record. Even a perfect choice of uniform grid size for every question recovered no additional hits. The strongest application gains involve locating and displaying evidence. All three full acceptance tests remain open. The review separates the case for testing a better book representation from the case for developing an evidence reader.

The [test that held the question fixed](zoom/evidence/SCOPE-PAIR.md) gave the reader two book-sized collections. Among 1,107 questions where a human edit changed the answer, the uncompressed attention-mass rule got both versions right zero times. The compact record got two pairs right by direct evaluation and the same count at 33 or 65,537 generated nodes. Retire this answer score too. Test whether a decoder can recover the distinction from full response vectors before asking a smaller record to preserve it.

A [conventional Gaussian location score](zoom/evidence/GUTEN-CONTROLS.md) tied the book field at 2,001 of 3,000 first passages. In the [corrected negation comparison](zoom/evidence/CONDA-SPLITS.md) the gradient reader scored 34.38% complete groups at 224 words and the strongest local comparator 38.16%. In [selective verification](zoom/evidence/SWITCH.md), a single update kept 3.48 of the equilibrium's 3.71 F1 points over equal fixed work. [The purchase log](zoom/evidence/SWITCH-ACCESS.md) shows ten difficult questions where the service opened the question but missed the right source.

## Three goals

| Goal | What a reader should be able to do | What counts as evidence |
|---|---|---|
| **Semantic zoom** | Start with one claim and expand it to a coherent explanation and the original source. | Retain prior claims, preserve qualifications and outperform strong summaries at each word budget. |
| **Drastically cheaper repeated inference** | Process a collection once, then ask thousands of different questions. | At equal quality, halve total time against the cheapest competitive alternative, including the initial write. |
| **Adaptive computation** | Spend less on clear cases and follow uncertain evidence further. | Beat fixed and randomized budgets at equal mean cost, protect difficult cases and identify when a decision is certified. |

The [third study](zoom/README.md) tests these goals separately. The [evaluation plan](zoom/PROTOCOL.md) defines the thresholds. A numerical certificate can establish which answer a particular scoring rule would select. Whether that answer is right is a separate measurement.

## What works today

These comparisons show where the approach helps and where it falls short.

| Test | Result | What remains open |
|---|---|---|
| [Supporting phrases on 60 books](zoom/evidence/GUTEN.md) | Expanding a 48-word view to 224 words raised complete matches from 675 to 1,126 of 1,800. Every earlier word stayed visible. | Keeping a qualification or a contradiction in a generated summary requires separate evaluation. |
| [Deciding how many passages to read](zoom/evidence/CEDAR-LIVE.md) | On 60 prepared books, the planner recovered 2,701 complete phrases in 16.54 seconds. Three fixed reads got 2,684 in 20.29 seconds. | The gain was 1.23×. Neural calls alone took 13.80 seconds, above the 10.14-second target. Higher precision beyond 128 bins gave no further matches. |
| [Training on complete expansion paths](zoom/evidence/HICKORY.md) | On 1,044 papers, preserving every earlier word gave 32.63 mean ROUGE-L. Independent training with the same requirement gave 32.71. | Changing the words at each width raised the joint model to 33.08 but removed earlier words on 979 papers. |
| [29 articles](zoom/evidence/VANTAGE.md) and [31 other articles](zoom/evidence/ELM.md) | The vote at layer 28 beat the full model by 15 answers on the first group and lost by ten on the second. A single forecast on the second group got 391 of 509 in 449 seconds including preparation. The full model got 395 in 580 seconds. | Keeping twelve positions active according to their differential effects got 382. Attention at the same width got 387. Both missed the quality target. |
| [Predicting which context to keep](zoom/evidence/MAPLE.md) | Keeping half of each passage preserved the full reader's answer in 1,544 of 2,048 cases using predicted influence, versus 1,482 with predicted attention. | This compares two choices with the passage supplied. The reader still changed 474 answers when both endpoints were present. |
| [Timing the reader with both passages supplied](zoom/evidence/HEMLOCK.md) | The learned field and reader took 4.16 seconds versus 6.95 for full reading, including position selection. Answer F1 was 88.42 versus 89.20. | The 1.67× gain assumes prepared features. The full adapted reader scored 89.85. Open retrieval and original encoding add costs. |
| [Serving 30,000 questions](zoom/evidence/QUEUE-LIVE.md) | A common reading budget took 166.98 seconds versus 769.87 for eight full reads per question. | The fastest qualifying alternative took 166.80 seconds. Large gains over the exhaustive reader do not imply twofold savings over a competitive one. |

[One pass per passage](zoom/evidence/POOL-LIVE.md) cut preparation and the first 30 questions per book from 501.88 to 125.47 seconds across 60 books versus the previous two-round service. That fourfold gain cost 11 complete quotations out of 5,400. [Recording breaks between words](zoom/evidence/PUNCT.md) reduced the earlier full index from 583 to 271 MB with exactly the same candidate quotations. [Fetching extra precision only when needed](zoom/evidence/WILLOW.md) reproduced every one of 57,600 fine-grained choices while inspecting 31.3% of the values by size. On this machine a direct scan in memory was 11.74× faster.

The strongest design is a reader that **keeps the original words, links the evidence and lets each excerpt expand**. On [19 novels](zoom/evidence/SCROLL.md), at 4,096 words the reader showed every required paragraph for 54.27% of questions averaged across books. Even a single continuous excerpt selected with the answer key could reach only 33.25%. Finding all four sources of a complex question remains difficult.

On [10,000 distinct requests](zoom/evidence/SURVEY.md), paying for more work only when needed cut one run from 283.82 to 93.21 seconds including setup. The closest simpler alternative took 94.51 seconds. The stronger goal of halving cost against the cheapest competitive alternative remains open.

Across [16 editions of 15 novels](zoom/evidence/SHELVES.md), a 41.54 MB retrieval memory replaced 4.40 GB of document vectors for one scoring rule. The compact and original readers found all required evidence in eight passages 452 and 451 times respectively on 1,547 questions. A stronger trained reader found it 547 times. The [adaptive search](zoom/evidence/WATER.md) reproduced every compact top eight while fully scoring fewer than one in a hundred contextual candidates. Exact quotation still needs the source.

For [a stronger retrieval model](zoom/evidence/VERTICES.md), the twelve-byte reader used 70.87 MB and recovered 81.39% of the original top eight. It found complete evidence on 615 of 1,953 questions, versus 626 originally. After finding a [limit on stopping early](zoom/evidence/LAST.md), we let the reader [open individual word matches](zoom/evidence/NEIGHBORS.md). It then matched the fine memory's three ordered lists together 97.08% of the time. A less expensive numerical search can still reproduce a bad answer.

On [1,366 reserved questions](zoom/evidence/FINISH.md), choosing the reading depth for each question increased complete evidence from 33.62% to 35.58% at the same average input allowance. The answer improvement remained uncertain. At 256 words, exact numerical optimization produced almost the same answer F1 as the approximate solution. By contrast, [fixing one packing error](zoom/evidence/GAUGE.md) in a published reader recovered 162 additional complete sets in a different retrieval test.

The [attention experiment](zoom/evidence/TANGENTS.md) gives a separate reason to study differential equations. Teaching a compact model how a response changes improved how well it preserved the differences between two books. Refining the numerical mesh alone soon stopped helping. [Compile a book locally](zoom/CATALOG.md) to try an approach that also preserves exact source addresses.

## Studies

| Study | Question | Report | Reproduce |
|---|---|---|---|
| Semantic zoom and inference | Which information belongs in the writer, and what can a reader safely skip? | [Research and findings](zoom/README.md) · [Mathematical results](zoom/THEORY.md) | [Reproduce the study](zoom/REPRODUCE.md) |
| Books and attention | Can a reader recover relationships and words after the original book activations are removed? | [Book fields PDF](bookfield/output/Vectorai-Book-Fields.pdf) · [Offline lab](bookfield/output/Book-field-lab.html) | [Reader and tests](bookfield/REPRODUCE.md) |
| Direction fields and tides | Can a picture suggest a differential equation, and when does an equation compress a long numerical record? | [Numerical pilot PDF](output/pdf/Vectorai.pdf) · [Offline lab](output/Vectorai.html) | [Commands and results](PILOT.md) |

To use a lab, download the HTML file and open it locally in a browser. Each contains the results it displays. The Python studies have separate installation instructions and test suites.

## How a book becomes a query

An encoder reads the book once and stores coefficients, passage addresses and any information needed to recover words. A question selects an equation with those coefficients. A trained diffusion model approximates its gradient field. A numerical solver follows the field, and a decoder turns the resulting state into evidence or tokens. The experiments also evaluate the same stored information directly to measure the contribution of the solver.

In *Alice’s Adventures in Wonderland*, the White Rabbit calls the first witness. The Hatter is the witness. One generated summary [confused the two roles](bookfield/results/narrative.csv) even with the right passage in hand. A successful representation has to preserve that distinction through the entire process.

- **Attention.** On two novels, a fitted model reduced the storage for one virtual attention layer’s half-precision key and value arrays by [factors of 34.8 and 46.7](bookfield/results/all_results.csv). These ratios apply to that layer alone. [Direct evaluation](bookfield/results/end_to_end.csv) of the fitted model was faster than the learned field.
- **Evidence.** The nonlinear field put a marked passage in the top three for [33 of 72 questions](bookfield/results/retrieval.csv). A direct weighted score reached 43. Sampling [2.51 billion velocities](bookfield/results/stress.csv) across the test set left the field score at 33.
- **Detail.** [Progressive reads](bookfield/results/scale.csv) exposed more events when the writer assigned priorities in advance. Directly reading those priorities returned the same passages. Automatic summarization through grid size alone remains an open problem.

See the [study plan](bookfield/PROTOCOL.md), [proofs and limits](bookfield/THEORY.md) and [source attribution](bookfield/legal/NOTICE.md). The [applications](APPLICATIONS.md) describe what an ideal system could do and how to test the difference.

## Where the idea began

The original project explored computer-assisted methods for solving differential equations from images. In this direction field, each arrow gives a local slope. The pale curve follows one possible solution. The [numerical pilot](PILOT.md) recovers a candidate equation from the image and tests how much precision it can support.

![Original direction field with a highlighted solution curve](resources/solution+curve+in+the+direction+field.png)
