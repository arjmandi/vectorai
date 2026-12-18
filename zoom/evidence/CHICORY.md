# Can perfect counting rescue the missing lists?

**Only 49 of 198.** Among questions requiring several exact intervals, 54 have no legal complete candidate in the retrieved inputs. For another 95, some incorrect answer with the right number of parts scores higher than every supported reference of that size. The remaining 49 are the absolute limit of changing only the number of components with the current endpoint scores. The earlier reader actually recovered zero.

[Design](../CHICORY.md) · [Proof](../THEORY.md#1003-the-exact-limit-of-changing-only-the-number-of-components) · [Original reader](LUPINE.md) · [Exact support](MULBERRY.md) · [Reproduction](../REPRODUCE.md#of-separate-number-from-location)

## Which information helps?

Use all 7,830 Natural Questions requests. For the 198 where every accepted literal alternative has multiple parts, give the grader selected information from one original annotation at a time. Use that annotation's number of parts in every intervention. An exterior means the first word of the first component and the last word of the last. The grader still has to optimize every interior boundary. The 48, 112 and 224 columns require a complete supported answer that also fits the wider boundary rule with at most three excerpts. These are bounds, measured before confidence filtering.

| Information supplied to the grader | Before display | 48 | 112 | 224 |
|---|---:|---:|---:|---:|
| None, actual top answer | 0 | 0 | 0 | 0 |
| Number of components | 49 | 40 | 44 | 48 |
| Number and exterior | 109 | 92 | 97 | 105 |
| All starts | 107 | 91 | 96 | 103 |
| All ends | 110 | 90 | 100 | 107 |
| Exterior plus all starts | 125 | 103 | 112 | 120 |
| Exterior plus all ends | 126 | 102 | 112 | 122 |
| Entire supported answer | 144 | 112 | 125 | 136 |

The 144 supported lists have a smallest possible count of two on 80 questions, three on 20, four on 21, five on 16 and six on seven. The raw top answer includes one correct component on 75 of the 198 pages. It proposes multiple components on just three of them, out of 22 such proposals across all pages. No within-count tie helped a missed list. Changing the count does not affect the ordering of two alternatives of the same size.

The original fixed endpoint scores could yield 51 lists given the number. The direct fit could yield 48. Enabling multiple components only inside the grader for the single-span fit would yield 53. Giving each the exterior too raises those bounds to 105, 107 and 109. On selection pages the primary can reach eight with count and 17 with the exterior, out of 30 multi-answer questions of which 22 have support.

Across the **full evaluation denominator**, the maximum possible improvement in exact list coverage from count alone at 224 words is +0.61 points [0.44, 0.80]. Supplying the exterior as well changes the bound to +1.34 [1.09, 1.61]. Simultaneous lower limits across the widths at that screen are +0.41 and +1.04. Each interval comes from 10,000 paired normalized-title draws. All 49 count successes are on the earlier short-answer panel. Only five of the 198 questions lie outside it and three have complete support.

A mechanism that recognizes a list needs both the right extent and good internal positions. A wrong earlier answer could also be preserved on later screens. These bounds grant the reference only to the grader. An actual reader must infer each boundary from the question and unmarked source and retain accurate single answers as well.

[Counts](../results/chicory_eval_summary.csv) · [Paired draws](../results/chicory_eval_paired.csv) · [Selection](../results/chicory_val_summary.csv) · [Anonymous title counts](../results/chicory_eval_titles.npz) · [Exhaustive subset checks](../tests/test_chicory.py)
