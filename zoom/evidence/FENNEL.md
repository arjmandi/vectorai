# What changes when a reader sees more of the page?

The fixed record and question were enough to show **508 more complete answers** between 48 and 224 words. The reader identified only **22 more literal answers**. The wider display helped people who could recognize an answer themselves in principle. We did not test how well people actually read it.

[Original scope](../CARAWAY-SCOPE.md) · [Decision protocol](../FENNEL.md) · [Selection](FENNEL-SELECTION.md) · [Unrestricted answers](CARAWAY.md) · [Where nesting costs answers](ANISE-LIMITS.md)

## Three screens, all 7,830 questions

Use up to three marked source intervals with their original positions. The chosen rule fixes one underlying answer estimate and support candidate. It can expose an answer only when all required words are visible. A verdict needs the whole issued long support. Every smaller display is contained in the next. Audit all source coordinates against the original word and token boundaries. The selected display lost no earlier positions, exceeded no word cap, cut no protected sentence and split no released token. These are checks on **source integrity**. The separate [negation test](BLUEBELL.md) still gives a reason to doubt actual interpretation.

| Outcome | 48 | 112 | 224 |
| --- | ---: | ---: | ---: |
| Mean actual words | 47.96 | 111.80 | 223.20 |
| Mean separate runs | 2.91 | 2.96 | 2.94 |
| All literal short spans from one annotation visible | 1,923 | 2,173 | 2,431 |
| Same outcome per all 7,830 | 24.56% | 27.75% | 31.05% |
| Same outcome per 3,340 with literal answers | 57.57% | 65.06% | 72.78% |
| A complete long support on screen | 296 | 1,245 | 2,381 |
| Both complete, same annotation | 243 | 975 | 1,794 |
| Correct issued literal address | 594 | 601 | 616 |
| Correct issued answer, including verdicts | 595 | 613 | 638 |
| Correct and visible source and answer, same annotation | 87 | 325 | 500 |
| Supported short F1 | 23.74 | 24.29 | 24.97 |
| Supported long F1 | 6.49 | 25.40 | 38.32 |

At 224 words the selected display made 492 short false alarms, 525 wrong answers on positive questions and 2,293 missed positives. There were 638 correct positives and 3,882 correct refusals. Seeing all the right text and giving the right answer are distinct events.

## Only the comparison with a continuous anchor is convincing

Each entry is complete short-answer visibility on the original denominator. Direct policies have access to the same neural observations, the same optimization, the exact product, one-step balancing and direct-feature estimators. Independent controls can choose again at each budget. We also include narrower guards, though they can cut sentences protected by the wide guard.

| Words | Nested field | Strongest direct | Difference, individual 95% | Simultaneous 95% |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 24.56% | 25.57% | −1.01 [−1.42, −0.61] | [−1.51, −0.52] |
| 112 | 27.75% | 29.35% | −1.60 [−2.04, −1.16] | [−2.15, −1.08] |
| 224 | 31.05% | 33.51% | −2.46 [−2.93, −2.01] | [−3.04, −1.90] |

Across levels the mean of 27.79% beat the strongest continuous anchors by **+5.21 points** [4.65, 5.72]. It lost **1.69** [−2.05, −1.35] to the strongest direct choices, with the same point gap against one fixed direct competitor. Restricting direct alternatives to the same wide guard gave −1.12 [−1.37, −0.93]. Adding a nesting requirement still gave −0.17 [−0.35, −0.07]. The selected rule also trailed the strongest direct visible short-answer F1 by 1.70 points [−2.60, −0.99]. Goal one remains open.

The best direct placements showed 2,002, 2,298 and 2,624 literal answers. They cut at least one wider-guard sentence on 2,540, 2,697 and 2,793 pages, respectively. Their independent 112- and 224-word screens lost earlier words on 3,690 and 3,763 pages. The preselected primary never does either. The extra guard is conservative. A mechanical violation may concern a table or an ambiguous marker. It does not mean every such screen reversed a claim.

The [full question overlap audit](CARAWAY.md) matters here. Among 3,653 questions outside the earlier MRQA development work, only 87 have literal short answers. The chosen method shows 13, 16 and 17 of those 87 and trails the direct controls on the unchanged 3,653 denominator. This panel has very little independent literal coverage. We keep its results next to the full and familiar strata.

## Cost and reproducibility

Each of 136 display rules uses at most the same 16 proposed parents per page. The [placement manifests](../results/fennel_eval_views.csv) count parent slots under the legacy heading `reads`. The [neural operations audit](../results/fennel_cost.csv) distinguishes 125,280 possible slots, 3,039 unfilled, 122,241 selected and 19 with no visible words. The reader actually ran **122,222** times on 14,309,513 real and 14,753,776 padded WordPieces. The scans ran offline with shared observations and other work active. They establish neither a full service speedup nor a cheaper adaptive reader.

The paired comparison uses 10,000 normalized-title draws and reselects the strongest rival on each. An independent replay uses only anonymous counts on 6,930 titles. Per-width simultaneous limits use the union bound across widths. The intervals condition on the development selection and do not account for every exploratory question in this project.

[All screen outcomes](../results/fennel_eval_screens.csv) · [Paired uncertainty](../results/fennel_eval_paired.csv) · [Replay](../results/fennel_eval_display.npz) · [Exact one-width optimization](../THEORY.md#964-an-exact-display-at-one-resolution-with-obligations-from-earlier-screens)
