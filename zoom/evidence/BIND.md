# Paying for a jump between two quotations

[Decision](../results/bind_decision.csv) · [Study rules](../BIND-DISPLAY.md) · [One-window trial](GUTEN.md) · [Scaling to one million phrases](BIND-SCALE.md) · [Public replay](../REPRODUCE.md#iy-price-a-jump-between-excerpts)

**Several excerpts beat one. The field did not clearly beat the strongest alternative for choosing several.** At a charge of four word equivalents per excerpt the price rule found **2,782** complete supporting phrases in 5,400 views. A continuous window found **2,708**. Starting from the largest display and working backward reached **2,799**. None of these three removed any earlier word when zooming in.

This is a follow-up on the same 60 books after seeing the one-window results. All 1,800 questions kept the same 460,075 possible phrases and predicted weights. No reader obtained a new observation. We [fixed the displays](../BIND-VIEWS.sha256) before grading this comparison. The uncertainty below describes variation over those books. There is no independent confirmation on fresh books.

## What one field tells a reader

For a proposed display $X$ count its words and its separate runs. Each run costs an additional $h$ word equivalents, including the first. With $h=4$, two 20-word excerpts separated by a two-word gap cost 48. Including those two words gives one 42-word excerpt costing only 46. This matters whenever an address or a break takes attention to read.

For each possible supporting phrase pay its predicted reward **only if every required word is present**. At a given reading price maximize the sum of those rewards minus the price times the display cost. Extend the right endpoint of every phrase by $h$. On the extended line ordinary length now encodes the minimum cost of containing the original words. Read a word back only when every position in its extension was purchased. This transformation preserves both the optimal value at every price and at every budget, [including gaps and exact ties](../THEORY.md#798-paying-for-an-address-by-extending-each-interval).

For each cell between consecutive endpoints, let $u_i$ be the price at which it first becomes worth buying as the price falls. These numbers solve the [subgradient flow](../THEORY.md#39-one-equation-for-all-prices-of-complete-evidence) with solution $z(t)=(1-e^{-t})u$. Original words enter at the minimum of these values on their required cells. The field gives the largest optimal display at every price. A larger integration time simply rescales the solution. A lower price makes more words affordable. The text remains stored separately, and the forecast depends on the question.

A strict word allowance can cut through a group of words at the same price. For example, a two-word phrase worth 50 and a separate one-word phrase worth 24 have different optimal answers at budgets two and one. They cannot both appear as independently optimal choices in a nested plan. Our rule buys the affordable higher-priced groups, optimizes the interrupted group within the remaining charge and retains earlier choices. A separate [integer solver](../THEORY.md#802-exact-hard-limits-by-keeping-the-address-minus-the-budget-fixed) solves each hard allowance freely or conditional on the choices at another width.

## What users would see

The limits of 48, 112 and 224 include the charge. One continuous display therefore gets 44, 108 or 220 words. The score asks if the complete marked phrase appears **inside one excerpt from one original passage**. A passage boundary still separates source text even if adjacent words share one address run. No score can come from stitching fragments together. The charge is a modeling assumption. It has not been measured in human reading time or tokenizer positions.

| Method at charge four | 48 | 112 | 224 | Complete | Words shown | Runs | Earlier words dropped |
|---|---:|---:|---:|---:|---:|---:|---:|
| One continuous window | 638 | 945 | 1,125 | 2,708 | 669,600 | 5,400 | 0 |
| **Field, complete the tied group** | **648** | **975** | **1,159** | **2,782** | **624,962** | **11,719** | **0** |
| Field, ties in address order | 596 | 964 | 1,157 | 2,717 | 640,015 | 12,460 | 0 |
| Start small, add what fits | 645 | 962 | 1,158 | 2,765 | 635,470 | 12,185 | 0 |
| Start large, then restrict | 652 | 982 | 1,165 | **2,799** | 635,513 | 11,699 | 0 |
| Independent hard limits | 645 | 980 | 1,165 | 2,790 | 637,029 | 11,818 | 5,334 |
| Sort hypotheses by mass | 626 | 949 | 1,137 | 2,712 | 626,733 | 14,536 | 0 |
| Sort by mass per cost | 603 | 922 | 1,115 | 2,640 | 610,546 | 18,760 | 0 |

Against one window the primary rule gained 249 matches and lost 175. It improved 170 questions and hurt 157, with more successes in 34 books and fewer in 19. The mean advantage was **1.37 percentage points** [0.24, 2.48], using 10,000 paired book resamples and seed 88144. Each width by itself had an interval crossing zero. At the smallest width 454 requests used multiple excerpts. At the largest 1,660 did. No primary view was empty. Across all widths 19,362 charge units remained unused.

The completion step added 65 matches over breaking ties in address order, **+1.20 points** [0.80, 1.61]. Against starting large the difference was **−0.31** [−0.67, +0.02]. The field retained earlier words with a mean predicted reward of 0.6074 versus 0.6146 for independent optima. It attained the independent maximum on 2,184 of 5,400 views. The fractional price bound averaged 0.6374, certifying equality on 231 of the primary views. Each bound concerns predicted reward. Human evidence recovery need not obey that bound.

## Where the forecast misled us

In book 99, question index 4 in the published ordering, at budget 224, five excerpts covered 204 words for exactly 224 units. Predicted credit was 0.7663. The continuous alternative at addresses [40910, 41130) had only 0.3389. It recovered the required phrase. The five-excerpt answer included [41083, 41130) but missed the full phrase. In **141** views the field achieved higher predicted credit than the single window while losing a real match. In 234 views with higher credit it gained a real match. This counterexample is recoverable from the public [coordinates and scores](../output/bind-views.npz) and [binary marks](../output/bind-grades.npz).

## How sensitive is this to the charge?

| Charge per run | Price rule | One window | Start large | Difference from one window in points |
|---|---:|---:|---:|---:|
| 0 | 2,839 | 2,758 | 2,860 | +1.50 [0.37, 2.65] |
| 4 | 2,782 | 2,708 | 2,799 | +1.37 [0.24, 2.48] |
| 16 | 2,512 | 2,468 | 2,516 | +0.81 [−0.02, 1.63] |

With the four-unit charge levied only on the multi-excerpt reader, the original one-window method kept its 2,758 hits. The remaining gap was 0.44 points [−0.72, 1.61]. How a product charges for the first address therefore matters.

We checked all 129,600 outputs across the eight rules, three charges and three widths, spanning 300,154 runs. The zero-charge single window exactly reproduced the earlier choices. The two integer price solvers and an independent allocation check agreed. The direct hard-limit calculation agreed on the first question of every book for every charge. For charge four the field and layout took 0.334 seconds to prepare and completing the interrupted groups took another 0.504 across 1,800 questions. The backward pass on a prepared layout took 2.017 seconds. One continuous selection alone took 0.130 seconds. These are diagnostic solver measurements with predictions already available. They are small relative to [actual inference](GUTEN-LIVE.md).

[Every budget](../results/bind_summary.csv) · [Paired uncertainty](../results/bind_comparisons.csv) · [Book results](../results/bind_books.csv) · [Checks](../results/bind_checks.csv) · [Timings](../results/bind_clock.csv).
