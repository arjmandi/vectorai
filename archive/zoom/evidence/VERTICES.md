# Can a small book memory preserve a stronger model?

**At twelve bytes per position it keeps most of the numerical ranking.** Across 20 editions of 19 works, a 70.87 MB memory took the place of 1,038.97 MB of half-precision passage vectors. With a fresh question it reproduced **81.39%** of the original top eight. All marked sources appeared in eight paragraphs on **615 of 1,953 questions**, compared with **626** for the original. These are eleven fewer complete cases. The interval still allows a drop larger than one percentage point.

A more serious problem emerges on questions needing four separate sources. Neither three nor twelve nor 24 bytes recovered all four in the first eight paragraphs **even once in 509 attempts**. The original model did this once. A trained reranker with more signals did it six times. The work of finding a connected answer is still missing, even with exact scores.

[Question and literature](../VERTICES.md) · [Frozen choices](../VERTICES-MENU.md) · [Scores](../results/vertices_quality.csv) · [Gains and losses](../results/vertices_changes.csv) · [Uncertainty](../results/vertices_pairs.csv) · [Numerical proofs](../THEORY.md#424-a-gradient-for-an-entire-passage-including-all-its-words) · [Reproduction](../REPRODUCE.md#dm-fit-compact-approximations-to-the-pretrained-passage-scores)

## What information did the gradient add?

For each of 32 directions in the question, a paragraph offers an array of token vectors. The largest dot product is its response. Average the 32 responses. The identity of each winner tells us how this score would change for a small change in the question. **Two sentences can give exactly the same score on one question while reacting differently to a nearby question.**

Store a center per word type, optional local detail and a short affine correction per paragraph. At writing time, ask 256 training questions. Fit the discrepancy between the compact and original readers on those questions. We can train this correction using just the scores, or we can also use how the winning words change the scores. The latter is the gradient method. The decoded packet never sees the original passage vectors during a new search.

| Three-byte correction | Score error | Top-eight overlap | All sources in eight |
|---|---:|---:|---:|
| Ordinary, 256 questions | 16.54% | 70.29% | 579 |
| Ordinary, 512 questions | 15.52% | 71.38% | 582 |
| Gradient alone plus mean | 16.02% | 70.86% | 586 |
| **Gradient and 256 scores** | **15.13%** | **71.70%** | **579** |

With equal weight for each work, the matched gradient improved overlap by **1.37 points [0.72, 1.91]** versus 256 ordinary observations. Against twice as many ordinary observations the estimated gain was 0.36 points [−0.16, 0.86]. The error reduction remained detectable in both comparisons. Even at twelve bytes, the gradient raised overlap over ordinary fitting by 1.02 points [0.48, 1.57]. Matching the numerical function more accurately did not reliably translate into a better answer. The primary three-byte record gained 18 complete sets and lost 65 relative to the original.

These are simultaneous percentile intervals from 20,000 paired resamples of 19 works, using the predeclared adjustment for 18 quantities. The first 16 editions provided 1,643 training questions. Eight more supplied 749 questions for choosing among 43 options. We wrote and verified the 26 selected records on each of the 20 remaining editions before reading their new questions. Earlier studies had already used these titles. This is a new comparison on familiar material.

[Validation](../results/vertices_val_scores.csv) · [Selection](../results/vertices_choices.csv) · [Address checks](../results/vertices_test_ranks.csv) · [All twenty editions](../results/vertices_editions.csv)

## How much can the reader forget?

The books contain 4,696,379 words in 92,372 paragraphs. Rates are per one of 5,411,306 retained positions after the model's masking and length rules. Each packet includes its own directory, context codes, transforms or corrections as applicable, and integrity data. Each size below includes one 5.94 MB shared dictionary when required. For the residual control, the two-bit residual plus four bytes for the center and scale costs 28 bytes per position before the passage directory. The original ranking was computed with the unrounded model. The first row shows a smaller storage baseline than those original binary32 vectors.

| Method | MB | Score error | Top-eight overlap | Any in 3 | All in 8 | All in 32 |
|---|---:|---:|---:|---:|---:|---:|
| Original, binary16 storage | 1,038.97 | 0.21% | 99.83% | 1,610 | 626 | 841 |
| Original, binary32 score target | 2,077.94 | 0 | 100% | 1,611 | 626 | 840 |
| 2 bytes | 16.76 | 16.18% | 69.35% | 1,543 | 579 | 792 |
| **3 bytes** | **22.17** | **15.13%** | **71.70%** | **1,550** | **579** | **801** |
| 4 bytes | 27.58 | 13.69% | 72.80% | 1,559 | 591 | 799 |
| 6 bytes | 38.40 | 12.28% | 75.81% | 1,572 | 589 | 814 |
| **12 bytes** | **70.87** | **9.98%** | **81.39%** | **1,597** | **615** | **822** |
| 24 bytes | 134.07 | 6.64% | 86.96% | 1,610 | 623 | 821 |
| 3 bytes, geometric centers | 22.17 | 18.61% | 67.82% | 1,493 | 545 | 786 |
| 28 bytes, local residual control | 157.64 | 18.79% | 77.34% | 1,570 | 585 | 822 |
| BM25 | | | 25.32% | 1,256 | 469 | 655 |
| Hybrid | | | 61.30% | 1,634 | 648 | 887 |
| Trained reranker | | | 62.63% | 1,720 | 710 | 887 |

**How to read this table.** Error is the norm of the discrepancy after subtracting the mean score across each question's book, divided by the norm of the centered target. Overlap counts matching addresses, irrespective of order. The three columns on the right test against benchmark evidence. Keeping 81% of addresses does not mean 81% of questions had the same answer. The twelve-byte record kept the **entire** set of eight addresses in 295 of 1,953 cases. It gained 20 complete evidence sets and lost 31. It returned 1,271 words on average versus 1,208 for the original. Even the binary16 representation changed the order on 117 questions and membership on 26.

Moving from three to twelve bytes changes the information in the book. This is a family of distinct records. It does not retrieve the additional information by increasing the accuracy of the solver. Retaining both the three-byte word record and the twelve-byte fine record with one table costs **87.11 MB**. Adding the same 133.61 MB model and 0.71 MB tokenizer on both sides changes the twelve-byte storage factor from 14.66 to **5.72**. Exact quotations require the underlying text. Runtime arrays and program overhead are separate. The original encoder spent 1,450 seconds creating the twenty source arrays with other jobs active. The complete writer compared many choices. These totals do not measure fresh request latency.

[Source count](../results/vertices_inventory.csv) · [Exact packet sizes](../results/vertices_test_records.csv) · [Question checks](../results/vertices_test_ask.csv) · [Source preparation](../results/vertices_test_docs.csv) · [Writing stages](../results/vertices_test_costs.csv) · [Model sizes](../results/last_val_hardware.csv)

## Which targets did the twelve-byte memory meet?

| Criterion | Equal weight per work | Adjusted interval | Assessment |
|---|---:|---:|---|
| Error at most 20% | 10.08% | 9.19–11.10% | Supported |
| Retention at least 80% | 81.58% | 80.43–82.61% | Supported |
| Change in complete evidence at least −1 point | −0.58 | −1.51 to +0.44 | Inconclusive |

Weighting questions equally gives the same decisions. The lower limit on completion is then −1.64 points. Removing the disputed edition gives 31.53% versus 32.22%. On the 1,875 stricter cases we see 32.43% versus 32.96%. Neither sensitivity check closes the issue of quality. Without the stronger model's contextual choices, even the one-point estimate fails at three bytes.

**What to investigate next.** Paying for the richer record everywhere can squander resources. We [calibrated when to consult that record](../LAST.md) and prepared a [live timing from fresh questions](../LAST-CLOCK.md). The [separate encoder experiment](../TWINS.md) asks whether teaching the reader once across many books can also remove the original question encoder and the initial cost of large document vectors. These are different routes to a cheaper system.
