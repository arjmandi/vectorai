# Can every probability improve while the shortest view gets worse?

[Decision registered before development fits](../ACACIA-DECISION.md) · [Raw estimates](ACACIA-FORECAST.md) · [Guarantees](../THEORY.md#1036-what-is-the-largest-gain-we-can-promise-before-seeing-an-answer) · [Checks by question](../results/acacia_val_books.npz) · [Decisions before grading](../results/acacia_val_placed.csv)

**Yes, when the guarantee is for the mean squared error within each question.** The correction lowered that error on all 480 development questions. The 48-word view gained one quote and lost seven. Improving the mean over the many alternatives can harm the order of the few that matter most. All numbers here are exploratory on the 16 books used to choose the input model.

## How much correction was possible?

Use the literal source strings to list the possible hit patterns without knowing the question's reference. For each question ask how much squared error can be taken out of its forecast *even for the least favorable possible pattern*. The two bounds below enclose the best possible guarantee. The actual change can be larger if the observed target is easier than this worst case. Each question counts once regardless of how many displays were available.

| Maximum iterations | Positive guarantees / 480 | Mean lower bound | Mean upper bound | Observed error ↓ |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0.047527 | 0.170568 |
| 4 | 3 | 0.000014 | 0.004483 | 0.170544 |
| 16 | 42 | 0.000073 | 0.001056 | 0.170402 |
| 64 | 245 | 0.000204 | 0.000600 | 0.170125 |
| 256 | 461 | 0.000374 | 0.000522 | 0.169929 |
| 1,024 | 480 | 0.000472 | 0.000506 | 0.169879 |

[All 31 estimates](../results/acacia_val_scores.csv) · [Paired uncertainty](../results/acacia_val_reliability.csv)

The mean realized reduction was 0.000690 [0.000450, 0.000992] against the chosen original. Reselecting the best of the twelve originals within 10,000 paired book draws gave a range of [−0.002174, 0.000933]. It beat the simpler implication correction by 0.000316 [0.000225, 0.000421]. The unguarded final numerical iterate had a slightly better observed error of 0.169871, with a possible increase on one question. It retained the same source guard. No new model earns credit merely for having a formula for the projection.

The last correction changed 119,182 of 119,370 estimates. Yet the sufficient margin test could establish the final ordering at the exact projection for just 14, 5 and 5 independent winners and **zero** complete paths. An inconclusive margin says nothing about whether more iterations will actually change a decision.

## Did the source displays improve?

| Complete quotes out of 480 | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Best possible in this menu with the reference, nested | 245 | 344 | 362 |
| Best direct per width from 43 choices | 198 | 300 | 336 |
| Original estimate, joint decoder | 198 | 296 | 330 |
| Implication correction, joint decoder | 195 | 296 | 331 |
| Final numerical iterate, joint decoder | 190 | 296 | 334 |
| Certified probabilities, independent decoder | 192 | 298 | 330 |
| **Certified probabilities, joint decoder** | **192** | **298** | **333** |

[All placements](../results/acacia_val_displays.csv) · [Direct comparisons](../results/acacia_val_pairs.csv) · [With the same decoder](../results/acacia_val_ablation.csv)

The primary changed 239, 292 and 293 displays from the uncorrected joint decoder. Only 8, 6 and 3 changed whether the quote was visible. Relative to the strongest direct method reselected within each paired draw, the mean gap was −0.764 points [−2.014, −0.486]. Each level trailed. Even with perfect selection there are 235 questions where the shortest menu can never succeed. The oracle amounts were identical with and without nesting.

The joint decoder lost zero earlier positions and broke zero source guards. Independent decoding with the same probabilities dropped 2,233 earlier words at the first expansion and 3,246 at the second. Other sentences can still be partial. These automated guards do not verify all linguistic negation or the sufficiency of an answer.

## Work and scope

The initial construction of all 31 estimates and 93 readers on the saved proposals took 5.44 seconds for menus, 55.01 for the correction panel, 2.37 for placement and 1.29 for checks. Other experiments were running. Those stages exclude generating proposals and fitting models. They cannot establish a service speedup. The complete decisions and outcomes were regenerated, then the numerical summary was replayed from the public archive. The comparison on 60 familiar books is a separate test.
