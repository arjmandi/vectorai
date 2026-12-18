# Can an exact search recover the answers missing from the old layouts?

**It can protect the earlier passages. It still ranks many wrong answers first.** On 7,830 full-page questions the new planner put 2,201, 2,479 and 2,716 complete answers in view. The strongest direct choices reached 2,416, 2,635 and 2,832. Tripling the number of proposed events from 256 to 768 added only two net hits across the three widths. This is an exploratory test on a familiar panel.

[Hypothesis](../PEPPER.md) · [Frozen ordering rules](../PEPPER-PATH.md) · [Feasibility proof](../THEORY.md#974-the-lexicographically-best-reachable-evidence-path) · [Limits with an answer key](BASIL.md)

## Which part did we solve?

Take a proposed answer, such as a name in one paragraph and a date later on the page. A success at a given width requires all its words. Sort proposals by the reader's predicted probability multiplied by the number of screens that would benefit. For each proposal in order, keep it if there is any way to honor all earlier decisions and the protected passages in later screens. This leaves undecided words free to move. The final choice is exact for that priority order. A bad early prediction can still displace several good ones.

The experiment used a fixed [adapted reader](BORAGE.md), the [equilibrium over answer locations](TARRAGON.md), a protected boundary rule, and up to three excerpts per width. The planner received no references. Grading counts a complete human alternative at its original positions even when the answer pointer selected something else. Only 3,340 rows have such a text alternative. The other rows remain in the denominator.

| Complete answers in view | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Original committed excerpts | 2,218 | 2,483 | 2,723 |
| One update, 256 events | 2,178 | 2,465 | 2,711 |
| Equilibrium, 24 events | 2,190 | 2,463 | 2,704 |
| Equilibrium, 256 events, primary | 2,201 | 2,479 | 2,716 |
| Equilibrium, 768 events | 2,201 | 2,479 | 2,718 |
| Equilibrium chosen on 887 earlier rows | 2,202 | 2,467 | 2,707 |
| Best direct with the same commitments | 2,249 | 2,502 | 2,731 |
| Best direct from the expanded comparison | 2,416 | 2,635 | 2,832 |
| With the answer key and the same commitments | 2,793 | 2,916 | 3,067 |

## How much did extra resolution buy?

At 256 events the solve improved on one update by **0.18 percentage points** on average [0.05, 0.31]. Individually it added 23, 14 and five answers. The last interval included zero. Compared with 24 events it gained 0.17 [0.10, 0.24]. Compared with 768 it lost 0.009 [−0.021, 0.000]. The solver's advantage over the unchanged crop probabilities was 0.07 [−0.08, 0.22]. Both plain mixtures fell within 0.06 points. The narrow gain against a single update does not establish a need for the equation.

| Primary minus strongest direct, percentage points | 48 | 112 | 224 | Mean with paired 95% interval |
|---|---:|---:|---:|---:|
| Same commitments, 91 alternatives | −0.61 | −0.29 | −0.19 | −0.37 [−0.59, −0.22] |
| Same wide boundary and nesting, 616 | −1.07 | −0.64 | −0.70 | −0.80 [−1.08, −0.63] |
| Full direct comparison, 930 | −2.75 | −1.99 | −1.48 | −2.07 [−2.43, −1.80] |

The paired analysis resampled 6,930 normalized titles 10,000 times and reselected the best competitor at each width in each draw. Direct scoring options included single updates, the same search with other scores, and the previous strong methods. A protected layout may inherit upstream computation. The 887-row selection favored dividing each probability by the square root of its size. That variant lost 2.16 points [−2.51, −1.88] on average to the expanded direct comparison.

## What stayed safe?

The primary retained every required passage, visible pointer component and earlier word. It displayed 331, 1,504 and 2,797 complete supporting passages, adding 12, 15 and 16 with zero losses. Complete answers with a matching passage reached 281, 1,191 and 2,144. The literal answer pointer was correct and visible 824, 867 and 929 times. This illustrates the difference between displaying the words and identifying the answer. Eight first screens were empty. Keeping complete passages did not prevent losing 101, 60 and 43 previously visible text answers because many appeared in partial passages. The corresponding gains were 84, 56 and 36.

Screen construction processed 2,035,800 paths in 535.15 seconds across 260 methods with shared preprocessing. Raising the cap from 24 to 256 to 768 generated 563,412, 6,007,473 and 17,987,328 event and width proposals. This count includes mandatory and infeasible cases. These timings exclude the neural reader and cannot establish a service speedup. The increasing proposal counts and small return favor improving the predicted order before further increasing this cap.

[Blind outputs](../results/pepper_eval_views.csv) · [Work](../results/pepper_eval_cost.csv) · [All screens](../results/pepper_eval_screens.csv) · [Paired estimates](../results/pepper_eval_paired.csv) · [Selection](../results/pepper_val_screens.csv) · [Planner](../native/pepper.cpp) · [Grading](../src/pepper_grade.py)
