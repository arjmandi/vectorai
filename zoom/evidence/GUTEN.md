# Can a reader grow a quotation without losing its point?

[Design](../GUTEN.md) · [Reading a book](GUTEN-RETRIEVAL.md) · [Deciding what to inspect](GUTEN-INSPECTION.md) · [Measured time](GUTEN-LIVE.md) · [Several quotations](BIND.md) · [Reproduce](../REPRODUCE.md#iw-inspect-evidence-by-word-window-and-neural-input)

**Yes, on a specific test of evidence.** The short view held the complete supporting phrase for 675 of 1,800 questions. At 112 words, a further 282 became visible. At 224, another 169 appeared. Every word remained at its original source address. The reader missed 674 targets at the largest size, of which 299 had no match in the supplied text. The view can end mid-sentence. We measured recovery of the required phrase. We did not grade summary quality or answer correctness.

## What connects the words to the equation

A question and its book are the input. [The first search](GUTEN-RETRIEVAL.md) considers the complete book. Given the 32 most promising regions, the reader predicts both **where** the supporting text lies and **how far it extends**. A predicted location can be correct even though placing it in the middle of a 48-word view cuts off the reason why it matters.

Suppose a possible quotation covers the half-open word range $[a,b)$ with estimated importance $p$. At width $w$ a display starting at $x$ earns $p$ exactly when $b-w\le x\le a$. If the phrase fits, the field of changes in visible credit is a positive impulse at $b-w$ and a negative one at $a+1$. Sum these impulses, then integrate from the left with zero initial credit before the first event. This defines a scalar potential over display starts. The actual words stay in a reversible source store. The equation describes their value for this question.

For example, the words at addresses 70 to 87 fit in a 48-word excerpt starting anywhere from 40 to 70. Its credit enters at 40 and leaves at 71. If there is a second possible phrase at 143 to 155, a 112-word view can include both by starting anywhere from 44 to 70. Choosing the first view also affects the later views. At each width add the largest attainable sum for a narrower view contained inside it. Work back from the highest final score to obtain all three starts. [The proof](../THEORY.md#763-the-derivative-of-evidence-visible-through-a-sliding-window) shows why the nested calculation introduces no new types of change points.

A model predicts locations and lengths. We solve a signed measure exactly. This makes the information flow testable, including the contribution of the model and the contribution of the numerical method. The method does not synthesize missing words by drawing a denser picture.

## Fair comparison

The question sets are from [GutenQA](../GUTEN.md). The 100 books have no repeated questions or full passages under the [source checks](../results/guten_data.csv). Split by book into 24 for fitting, 16 for validation and **60 for test**. We kept each test question and all three widths, even when the phrase was absent or too long. Match a complete lowercase substring inside a single returned segment. Keep original passage breaks. A match created across two excerpts earns nothing.

We [fit 18 small boosted models](../results/guten_fit.csv) in 14.87 seconds, with a combined recorded size of 2,427,469 bytes. This excludes the frozen neural models and collection of examples. Three predictors estimate presence near the center, relative rank and centered-view credit. A conditional model places the boundaries of each plausible phrase. The validation winner blends the three location scores in proportions 40%, 40% and 20%, applies a 0.65 score multiplier before softmax, and keeps eight regions and up to 32 hypotheses per region. We round weights in units of $2^{-30}$. [Training choices and controls](../GUTEN-DISPLAY.md).

For the competing direct policy we optimized **one focus anywhere in the book**, so that all three views could stay centered on it. We also allowed direct centering on model or search addresses. The best validation focus used an equal blend of presence and relative rank, with the same softmax multiplier. On 480 validation questions the selected plan reached 717 successes versus 686 for the selected direct reader, out of 1,440. The [test coordinates](../GUTEN-TEST-VIEWS.sha256) were fixed before grading. Other comparisons are descriptive.

| Policy on the 60 test books | 48 words | 112 | 224 | Out of 5,400 | Earlier words removed |
|---|---:|---:|---:|---:|---:|
| Best possible knowing the text to find | 1,271 | 1,494 | 1,501 | 4,266 | 0 required |
| **Selected nested reader** | **675** | **957** | **1,126** | **2,758** | **0** |
| Selected direct reader | 657 | 926 | 1,102 | 2,685 | 0 |
| Direct focus on the same estimates | 652 | 926 | 1,097 | 2,675 | 0 |
| Grow the smallest answer greedily | 671 | 928 | 1,107 | 2,706 | 0 |
| Begin with the largest, then shorten | 665 | 951 | 1,124 | 2,740 | 0 |
| Optimize each width independently | 671 | 959 | 1,124 | 2,754 | 21,682 |
| Strongest observed common focus | 661 | 928 | 1,107 | 2,696 | 0 |
| Strongest observed nested plan | 676 | 977 | 1,137 | 2,790 | 0 |

**The primary comparison passed.** Recovery rose at each width, 164 views gained a match and 91 lost one compared with the direct reader. By question, 148 improved and 70 regressed. By book, 35 improved and 14 regressed. The average gain was **1.35 percentage points**, with a 95% interval of **+0.57 to +2.15** from 10,000 paired resamples of the 60 books, seed 201217. The equal-forecast gain was 1.54 [0.91, 2.19]. Against the stronger greedy order the gain was only 0.33 [−0.11, 0.80]. Against independent choices it was 0.07 [−0.35, 0.50]. The latter dropped earlier words on 686 questions. Independent optimization necessarily scores at least as well on the **prediction objective**, yet it found four fewer real phrases. The validation winner also fell 32 short of the best observed alternative in the larger test menu.

[Decision](../results/guten_test_criteria.csv) · [Availability](../results/guten_test_availability.csv) · [All policies](../results/guten_test_outcomes.csv) · [Paired uncertainty](../results/guten_test_contrast.csv) · [Changed views](../results/guten_test_changes.csv)

## Three different ways to increase resolution

1. **Show more words.** For a fixed nested plan, containment of the same substring can never worsen when the reader expands a view. Even with perfect information, 230 available targets were too long at width 48, and seven were too long at 112. This is a geometric guarantee. It says nothing about adding contradictory context or judging a summary.
2. **Solve on a finer grid at fixed widths.** The model and the word limits stayed fixed. Allowing starts every 16 words recovered 595, 936 and 1,124 matches. Every four words gave 663, 954 and 1,129. Moving to every word added another 12 successes overall but lost three on net at the largest width. The 16-to-one change brought 146 gains and 43 losses. Feasible sets were nested, so the optimized model objective never decreased. Actual matches can decrease. [All changes](../results/guten_test_levels.csv).
3. **Store a finer distribution of possible endpoints.** A separate empirical forecast used training offsets. It can [preserve all containment scores at specified widths](../THEORY.md#785-what-a-family-of-view-widths-must-remember) with a different coupling of its starting and ending points. One exact training representation went from 500 pairs to 251 and from 8,008 bytes to 4,024. The [quantile approximation](../results/guten_resolution.csv) bounds its absolute score error by $1/K$ per view for unit mass. On test, 4, 16, 64 and 256 quantiles gave 2,327, 2,523, 2,513 and 2,541 matches. Even the exact empirical profile gave one fewer than 256. Reducing numerical error does not improve the underlying forecast automatically.

Changing the **information supplied to the model** is a fourth intervention. Hiding answer location and uncertainty after the initial search reduced successes to 2,636. Removing propagation features after that search still gave 2,766. Both inherit the list found using propagation. We therefore cannot attribute the entire gain to the field. The controlled contribution at the earlier retrieval stage is [reported separately](GUTEN-RETRIEVAL.md).

## Where the time goes

Across 7,891,523 words in the test books, 460,075 nonzero hypotheses suffice for the selected forecast. The event calculation checked **747,721** positions and returned every start and every integer score obtained by checking **709,551,270** legal starts. In six balanced rounds it took **87.47 ms** versus **3.573 s** for all 1,800 questions, a **40.85×** improvement in selection after the forecasts exist. The approximate 16-word grid took 76.56 ms. The exact sparse computation cost an extra 10.91 ms over that coarse grid across the whole panel.

The three 32-bit starts per question occupy 21,600 bytes in total, assuming known book, question, widths and order. The numerical interval inputs occupy 7,361,200 bytes in the working representation. Constructing the 5,400 actual displays in memory took **18.32 ms** for 6,836 segments and 3,913,435 bytes. This excludes network delivery, user interface rendering, book preparation and request inference. The [live reader](GUTEN-LIVE.md) measures the expensive part. [Timing table](../results/guten_timing_summary.csv).
