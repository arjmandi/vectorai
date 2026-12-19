# Can we keep a short answer visible as we add context?

The first 887 full-page development questions show why nested display is hard. There are 305 questions with a human-marked literal answer. On the 48-word screen **151** of the 887 pages showed all the right words, but the answer pointer selected the right literal address on **49**. By 224 words the two counts were **203** and **50**. The first outcome concerns what a reader could find on screen. The second requires actually answering.

[Design](../FENNEL.md) · [Policies](../FENNEL-PLACEMENT.md) · [Solver and proof](../THEORY.md#964-an-exact-display-at-one-resolution-with-obligations-from-earlier-screens) · [Reader](CHERVIL.md) · [Evaluation freeze](../CARAWAY-LOCK.md)

## Visibility

The selection rule picked `average_half_mixed_keep` from 17 nested, wide-guard, three-run field policies on mean complete literal coverage. This reader combines direct and field estimates, balances the long and short probabilities, rewards full answers and source context, and preserves earlier source positions. It is one of 136 tested placements, with 94 direct controls including strong independent choices. No display step uses an answer label.

| What fits on screen | 48 words | 112 words | 224 words |
| --- | ---: | ---: | ---: |
| Complete marked short text | 151 | 176 | 203 |
| Entire marked long source | 24 | 105 | 207 |
| Both for the same human judgment | 22 | 90 | 166 |
| Correct issued literal address | 49 | 49 | 50 |
| Issued and correct short decision, including verdicts | 49 | 49 | 51 |
| Correct source and answer from one annotation, both shown | 5 | 23 | 40 |
| Mean words charged | 47.95 | 111.59 | 222.50 |
| Earlier positions lost or marked sentences cut | 0 | 0 | 0 |

## Strong direct alternatives change the conclusion

The entries below are mean **percentage points on all 887** questions across widths. Each rival may change with the width. The 10,000 paired normalized-title draws reselect that rival on each draw. These are exploratory development comparisons with a selected method. The intervals condition on that choice.

| Rival pool | Chosen | Rival | Difference and marginal 95% limits |
| --- | ---: | ---: | ---: |
| Continuous anchors | 19.92 | 17.44 | +2.48 [1.17, 3.75] |
| Same weights, each width chosen separately | 19.92 | 20.67 | −0.75 [−1.33, −0.19] |
| Direct, same wider guard and nesting | 19.92 | 20.29 | −0.38 [−1.08, −0.08] |
| Direct, same wider guard with independent choices allowed | 19.92 | 21.23 | −1.32 [−2.15, −0.76] |
| Strongest direct, including the original cue guard | 19.92 | 21.95 | −2.03 [−3.17, −1.17] |

The independent version of the chosen reader recovered 17 additional literal answers at 224 words. It lost earlier words on **446** transitions at 112 and **442** at 224. Under the narrower cue guard, the winning direct placements at the three widths crossed the wider guard on 310, 328 and 324 pages. A wider-guard violation means at least one mechanically protected sentence was cut. It does not show that the meaning actually flipped. The wider guard also blocks some unrelated words in long runs of table entries. The lead over continuous anchors does not satisfy the goal.

## Next constraint to test

The one-screen optimizer is exact for its input scores and earlier obligations. Its first screen cannot anticipate every later cost. Compare that forward schedule with jointly planned nested displays, and keep the independent upper bound for the **predicted** score separate from the human grade. Improve the answer model separately. An exact choice of screen cannot force the reader to recognize a span missing from its own candidates.

[Selected method](../results/fennel_selection.csv) · [All screens](../results/fennel_val_screens.csv) · [Paired uncertainty](../results/fennel_val_paired.csv) · [Anonymous title counts](../results/fennel_val_display.npz) · [Sealed views](../results/fennel_val_views.csv)
