# Can finer search recover the missing words?

**Only 60 more hits at rank twenty.** Of the 586 exact misses in 3,000 book questions, 526 requested strings occur in no released passage. In 470 of those cases the same contiguous sequence of alphanumeric tokens exists in the original passage. The exact misses remain misses. Among 519 questions with unreachable text but a correct address in the top twenty, searching those passages more carefully cannot change the official outcome.

[Plan](../YARROW.md) · [Proof](../THEORY.md#1022-a-fixed-source-limits-the-benefit-of-finer-retrieval) · [All twenty rankings](../results/yarrow_losses.csv) · [Attribution](../results/yarrow_availability.csv) · [Paired uncertainty](../results/yarrow_effects.csv) · [Original retrieval](GUTEN-RETRIEVAL.md)

## Two different meanings of a miss

The reader receives a question and the known book, divided into the original released passages. We count success if at least one of the first $k$ passages contains the exact required lowercased substring. The address marked as the generating passage is evaluated separately. An excerpt can occasionally occur elsewhere in the book. Each row partitions all 3,000 questions into found, available farther down and absent. The word count is an average of the cumulative volume returned by retrieval. It is not the final display budget.

| Passages | Found | Available outside | Absent | Original address reached | Of these, target absent everywhere | Mean words |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,001 | 473 | 526 | 2,455 | 455 | 363 |
| 2 | 2,224 | 250 | 526 | 2,714 | 491 | 764 |
| 3 | 2,281 | 193 | 526 | 2,780 | 500 | 1,163 |
| 5 | 2,343 | 131 | 526 | 2,853 | 511 | 1,973 |
| 10 | 2,391 | 83 | 526 | 2,906 | 516 | 3,976 |
| 20 | 2,414 | 60 | 526 | 2,931 | 519 | 8,108 |

The ceiling is 2,474 of 3,000 (82.47%) for the exact task. Perfect address retrieval would locate the string at its original address in 2,473 cases. A different passage accounts for one further possible success. On the 60 evaluation books alone the ceiling is 1,501 of 1,800, with only 38 additional possible at rank twenty. Requiring the actual words to fit inside 48, 112 or 224 trimmed words independently reproduces ceilings of 1,271, 1,494 and 1,501. Protecting context may lower them further.

## Why did 526 fail?

The first successful test anywhere inside one passage gives disjoint categories. Under each of the first three tests the same sequence of whole tokens was also found in the original generating passage.

| First change allowing a match | All 100 books | 60 evaluation books |
|---|---:|---:|
| Trim and collapse whitespace | 172 | 94 |
| Additionally normalize Unicode, quotes and dashes | 7 | 6 |
| Require identical contiguous alphanumeric tokens, ignoring separators | 291 | 164 |
| Remove diacritics or allow passage boundaries | 0 | 0 |
| Still unmatched | 56 | 35 |
| **Total strict misses** | **526** | **299** |

In the last 56, a minimum token edit against any substring of the original passage required one edit on 19, two on 6 and at least three on 31. This is diagnostic. Punctuation, hyphenation, quotation scope and speaker changes can matter to an answer. Of the 526 targets, 206 contained a listed negation cue and their respective original passages always contained at least one listed cue somewhere. This does not certify the same cue, its location or a correct interpretation. No source was repaired or relabeled.

## Does better ranking help?

The complete model was fixed in [the earlier study](../GUTEN-RANK.md). We compared it with the best of 19 other rankings, allowing the best method to change at every cutoff, metric and draw. This panel is exploratory. The alternatives include related ablations that share the same initial search. Discounted gain awards $1/\log_2(1+r)$ at the first successful rank $r$ and zero otherwise.

| $k$ | Exact recall % | Best other % | Gap in points [95%] | Discounted gain × 100 | Discounted gap [95%] |
|---:|---:|---:|---:|---:|---:|
| 1 | 66.70 | 64.20 | +2.50 [1.40, 2.90] | 66.70 | +2.50 [1.40, 2.90] |
| 2 | 74.13 | 73.27 | +0.87 [0.37, 1.27] | 71.39 | +1.51 [0.97, 1.85] |
| 3 | 76.03 | 75.87 | +0.17 [−0.33, 0.60] | 72.34 | +1.15 [0.68, 1.49] |
| 5 | 78.10 | 78.00 | +0.10 [−0.30, 0.47] | 73.19 | +1.12 [0.68, 1.48] |
| 10 | 79.70 | 79.70 | 0.00 [−0.30, 0.20] | 73.72 | +1.11 [0.68, 1.38] |
| 20 | 80.47 | 80.47 | 0.00 [−0.17, 0.00] | 73.92 | +1.11 [0.71, 1.36] |

Among 10,000 paired whole-book draws, simultaneous 95% bands use the maximum absolute deviation of each metric's six gaps. Only the first recall gap clears zero simultaneously. All six discounted gaps do. On the 60 evaluation books the first recall gap is +2.67 points [1.22, 3.33]. Early placement is the most visible benefit. Nothing in this comparison proves that the final short views yield better answers or attributes the full effect to the field.

## Why published numbers are informative but insufficient

[TopoChunker, Table 1](https://arxiv.org/pdf/2603.18409#page=6) gives 64.59% and 70.29% recall at three and five on 3,000 questions across 100 books, with discounted scores of 56.95 and 59.03. It changes the segmentation and uses a different model pipeline. The scorer and the underlying paired predictions have not been independently matched here. [LumberChunker, Table 1](https://aclanthology.org/2024.findings-emnlp.377.pdf#page=4) reports 48.28% at one and 77.92% at twenty. Our retrieval uses the released segmentation plus several independent neural evaluations per request.

Conversely, [LGMGC, Table 1](https://arxiv.org/pdf/2501.09940#page=6) reports 86.78% at five and 94.89% at twenty, both above this exact ceiling. [Its assignment rule](https://arxiv.org/pdf/2501.09940#page=4) chooses a passage by ROUGE similarity. [A six-method study](https://arxiv.org/pdf/2602.16974#page=6) counts overlap with a relevant paragraph. These different definitions can give a hit when our exact quotation cannot. A state-of-the-art claim would require identical materials, scoring, budgets and paired data.

The [independent reconstruction](../experiments/yarrow.py) matched all 10,000 prior book × policy × cutoff records on hit counts, first-hit discount, original address and volume. The diagnostic was computed twice from the source release, then replayed from the [numeric archive](../results/yarrow.npz). Its records contain counts, ranks and flags only, plus book numbers, split and method names.
