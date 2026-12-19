# Can a reader use the information in the gaps?

**Learning how to distribute skipped words lowered the training diagnostic, with no reliable gain in answer F1.** With a quarter of passage updates the new model scored 86.91 versus 86.81 for the same training without the extra path. The difference was +0.11 points [−0.47, +0.70]. Even a reader that simply gives each skipped word to the nearest survivor scored 87.03. It also took fewer vector additions.

[Hypothesis](../LINDEN.md) · [Conservation proof](../THEORY.md#990-how-much-context-reaches-either-side-of-a-gap) · [Training](../LINDEN-FIT.md) · [Numerical audit](../LINDEN-REPLAY.md) · [Frozen tests](../LINDEN-CHECK.md) · [Follow-up on work](../LINDEN-WORK.md)

## What was measured?

Each question came with the annotated paragraph and one highly ranked rival. Choose the source and return an exact quotation. There were 1,024 requests on 48 articles per panel, including all failed predictions. The same familiar first panel selected checkpoints by validation loss. The second panel did not select checkpoints. Its outcomes were already known from earlier work. This comparison omits finding the paragraphs in a full collection. It cannot establish the cost of serving 10,000 fresh requests.

Keep the question and special tokens, the original source addresses, both of [POPLAR's final messages](POPLAR.md) and the [PINE selector](PINE.md). A 160-dimensional stored vector describes each passage position. For each gap distribute the omitted vectors to the survivors on either side in proportion to the probability of reaching them first on an unbiased walk. This can be computed without simulating a walk. Train a small adapter to inject these left and right messages and the surviving vector into the reader at the two cuts. The alternatives split evenly, use only the nearer survivor, keep only the surviving vector, or omit the adapter.

All five models saw 37,273 questions with two passages each, twice. Each pass had 2,332 updates, with the same order, input lengths, selected positions and targets across arms. Each selected its second pass. [Training](../results/linden_fit_flux.csv) used about 36 minutes for the flux model's two passes here, on shared hardware. [Initial numerical checks](../results/linden_pilot.csv) found a small difference between training and ordinary forward execution. Endpoint winners were unchanged on the pilot. Independent runs repeated the training gradients and updates. Ordinary inference is used for reported answers.

| Rule | First-panel loss ↓ | Second-panel answer F1 | Correct paragraph | Exact wording | Exact marked position |
|---|---:|---:|---:|---:|---:|
| [Distance-weighted split](../results/linden_fit_flux.csv) | **0.40599** | 86.91 | 95.61% | 75.68% | 68.75% |
| [Equal split](../results/linden_fit_average.csv) | 0.40878 | 87.01 | 95.61% | 76.07% | 69.14% |
| [Nearest](../results/linden_fit_nearest.csv) | 0.40760 | **87.03** | 95.51% | 75.98% | 69.04% |
| [Survivor only](../results/linden_fit_self.csv) | 0.42614 | 86.63 | 95.41% | 75.29% | 68.46% |
| [No adapter](../results/linden_fit_none.csv) | 0.43227 | 86.81 | 95.61% | 75.59% | 68.46% |
| Earlier POPLAR reader repeated | — | 86.91 | 95.90% | 75.78% | 68.46% |

Answer F1 here averages token overlap. Exact wording is the earlier normalized exact-answer score. A position requires the correct paragraph and the marked source coordinates. Repeated words can receive text credit at the wrong position. [All scores](../results/linden_summary.csv) · [Article totals](../results/linden_articles.csv) · [10,000 paired article draws](../results/linden_paired.csv)

## What is the strongest competitor?

The [prespecified test](../LINDEN-CHECK.md) over all 127 other quarter-fraction methods failed. The leading adapted ASPEN control scored **88.97 F1**, for a difference of −2.06 [−3.09, −1.23]. The masked control uses the selected endpoints but updates **all** the words. It is an informative upper reference for the effect of deleting context. Treating its nominal quarter fraction as one quarter of reader work would be incorrect.

The [subsequent audit](../results/linden_costs.csv) puts all 268 first-panel and 318 second-panel decisions on the same matrix multiply-add accounting, including padding and adapters. For the common index, 95 rivals used no more active or padded arithmetic than the flux reader at quarter width. The best on the second panel was nearest. Reselecting the strongest inside each draw gave **−0.12 [−0.86, +0.14]** F1. Giving extra book-only ASPEN alternatives their online arithmetic without charging their additional index did not reverse the result. [All equal-work contrasts](../results/linden_equal_work.csv)

| Passage fraction | Flux F1 | No adapter F1 | Active products / full | Padded products / full |
|---|---:|---:|---:|---:|
| 1/8 | 83.57 | 83.16 | 20.92% | 29.09% |
| 3/16 | 85.49 | 85.61 | 26.42% | 35.41% |
| **1/4** | **86.91** | **86.81** | **31.94%** | **41.76%** |
| 3/8 | 88.30 | 88.31 | 43.28% | 55.10% |
| 1/2 | 89.08 | 89.15 | 54.72% | 68.90% |

At a quarter the flux model uses 2.600 trillion active and 3.521 trillion padded multiply-adds. Accumulating its messages involves 138.81 million scalar additions versus 76.76 million for nearest. The padded adapter inputs span 595 MB across all batches. Transfer, preparation and storage are additional. Measured execution of the whole comparison, with all methods run together, cannot establish an individual speedup. [First run](../results/linden_tune_read.csv) · [Second run](../results/linden_check_read.csv)

## Could any tested rule pass at half the arithmetic?

For each eligible method take the worse of its answer F1 and correct-source margins, then maximize over methods in each draw. This is a retrospective opportunity test. The answer and source must come from the **same** method. The most demanding full references scored 90.12 F1 and 97.17% correct source. At half active arithmetic on the second panel, the best of 152 methods scored 88.50 and 96.39%. Its padded cost was still 61.7% of full. Under **both** half budgets, the best of 114 was POPLAR with a uniform three-eighths allocation at 88.01 and 96.58%. Even this optimistic best joint margin was −2.11 points [−3.19, −1.01]. Against the original reader alone the margin was −1.19 [−2.48, +0.37]. Neither mean passes the one-point test. [Recomputed joint margins, with both panels and all references](../results/linden_half_work.csv)

A better message on the same skipped positions does not close the gap. A useful next test should change which positions are processed per question and measure how much of the failure was already determined when the reader removed the source endpoints. The [full-service constraint](QUEUE-LIVE.md) remains stronger than this arithmetic check.
