# Where should the model measure the gradient?

**For four passages, changing the position of one measurement can recover information that no increase in resolution along the original line can supply.** Five carefully placed measurements can also be twice as robust to error as the best four using the same three probability settings. This holds for the scores of every possible subset under independent passage exposure. The cost of learning a reliable field remains a separate question.

[Design](../PROBES.md) · [Proof and limits](../THEORY.md#485-all-resolutions-on-a-line-can-leave-an-exact-ambiguity) · [All grid sets](../results/probes_grid.csv) · [All corner sets](../results/probes_corners.csv) · [Exact weights](../results/probes_inverse.csv)

## What is the measurement?

Imagine a control for each paragraph. One means the reader sees the paragraph, zero hides it and one half independently shows it half the time. At any setting, ask how the expected answer score changes when each paragraph is definitely shown instead of definitely hidden. That list of four changes is the gradient. We also know the score when nothing is shown. We want the 15 other scores.

The simplest zoom moves all four controls together. We can build two readers with exactly the same score on the empty screen and exactly the same gradients along that entire line. Away from the line one gives full credit and the other zero. For example take $1/2$ plus or minus half of $(p_1-p_2)(p_3-p_4)$. On a screen showing just paragraphs one and three the two scores are one and zero. Both readers give the same total at every common exposure and the same four individual derivatives there.

## An exhaustive check of measurement positions

Each site has four coordinates. We first gave each coordinate three possible settings, zero, one half or one. This gives 81 possible sites and **1,663,740** sets of four sites. We checked all of them using integer arithmetic, grouping together changes of paragraph names. Only 167,952 sets recover all 15 unknowns. Of the 24,432 placements that let all four controls increase along one path, **124** recover all of them.

| Four-component measurements | Sites | Unknowns recovered | Worst error factor |
|---|---:|---:|---:|
| All controls equal, center only | 1 | 4 | Underdetermined |
| All equal, two endpoints | 2 | 8 | Underdetermined |
| Endpoints and center | 3 | 12 | Underdetermined |
| All equal, any four or more distinct depths | ≥4 | 13 | Underdetermined |
| Endpoints, center and one control raised at the center | 4 | 15 | 14.67 |
| Best increasing path in the three-setting grid | 4 | 15 | 10 |
| Best unrestricted in the three-setting grid | 4 | 15 | 8 |
| One example allowing other settings | 4 | 15 | 7.34 |
| Five selected on/off settings | 5 | 15 | **4** |

The third column counts independent directions of information. An incomplete result can still give the full-prompt score exactly. The last column is the smallest possible worst error multiplier when the empty score is exact and every gradient component can have a small error of either sign. For example, with component errors bounded by 0.001 the five-site design recovers every score within 0.004. No arrangement with any number of sites can improve this uniform guarantee for arbitrary bounded errors. Errors that are small on average or statistically independent are different models.

## Which placements work?

* For a **one-way slider**, start with all off, raise controls 2, 3 and 4 to half, raise control 1 all the way, then raise the others fully. Exactly four sets reach factor ten, one for each choice of the distinguished paragraph.
* For **four free measurements**, start with all off, show only paragraph 1, keep 1 on while moving all others to half, then turn 1 off and all others on. There are 28 arrangements at factor eight. The [rational example](../src/probes.py) uses additional settings and has factor $293759/40032$. The search does not establish a minimum over arbitrary real settings.
* For **five on/off measurements**, use the empty screen, paragraphs 2 and 3, paragraphs 1 through 3, paragraph 4 alone and finally 1 and 4. Each measurement reveals the differences to the four neighboring screens. Every screen is at most four observed steps from the empty one. Of 4,368 sets of five corners, 480 connect the entire graph and 78 attain the optimum factor four. None of the 1,820 sets of four corners can identify every value.

The [independent rational calculation](../results/probes_designs.csv) verified the inverses of the successful examples. The [exhaustive search](../native/probes.cpp) used 76,545 distinct cases after accounting for symmetries. Four gradient measurements already supply sixteen scalars in addition to the known empty score. For an unknown reader that only returns one score per prompt, obtaining an exact gradient is itself expensive. This theorem concerns placement and error, with no free information or speed gain assumed.
