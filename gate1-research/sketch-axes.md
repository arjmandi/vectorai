# One bit sufficed when the true alternative was available

At the 64 measured positions in each of 20 development records the target was in the competing pair **1,069 of 1,280 times**. In these 1,069 cases the direct sign of the [contextual projection](sketch.md) always picked the correct wordpiece. The other 211 cases cannot be fixed by a decoder restricted to choosing between those two alternatives. This explains a limit of the proposed observation and a simple reader. The evolving law and other readers can still choose outside the pair.

[Code](sketch_axes.py) · [Per-record observations](sketch-axes.json) · [Paired uncertainty](sketch-axes-checks.json) · [Tests](test_sketch_axes.py)

## What goes wrong in a rotated frame?

Use the independently generated 448-byte records. Start with one conditional update on the common prefix and leave all 256 unmeasured positions untouched. On the other 64 choose the second candidate if $(B^\top s)_i\ge 0$, and the first otherwise. This [alternative decision rule](sketch_axes.py) uses the paid measurement family. No fitted scale or original coordinates enter its choice. It is an exploratory read before UTF-8 validation, contextual lift and question evaluation.

The mixed signs retain no measurement magnitude. Write $y=Bz$, $s_j=1$ for nonnegative $y_j$ and $-1$ otherwise, with orthogonal $B$. Even granting the unavailable best scalar $a=\|y\|_1/k$,
$$
\min_a\|z-aB^\top s\|^2
=\min_a\sum_j(|y_j|-a)^2
=\|z\|^2-\|y\|_1^2/k.
$$
This follows by completing the square. For any positive scale, each misclassified coordinate pays at least $z_i^2$ in coordinate error. The twenty mixed records give 361.302 squared error at their best individual scales, including a lower bound of 85.003 from 180 sign reversals. These are unitless coordinates. The number cannot be added to contextual state error.

There is also a simple ambiguity test. Reflect a single coordinate $i$ so the new observation before rounding is $y-2B_{:i}z_i$. On 102 of 1,280 mixed coordinates even this reflection left **every** bit unchanged. None did for the axis records. These are numerical tests on fixed real coordinates and fixed prefixes. The reflected vector might be infeasible as a contextual embedding of any actual text. This count cannot lower-bound word errors of every decoder.

## First choices

| Rule | Correct / 6,400 | Gained from prefix | Lost from prefix | Errors in measured pairs | Errors outside |
|---|---:|---:|---:|---:|---:|
| One update on prefix, ignoring final 64 bits | 5,559 | 0 | 0 | 425 | 416 |
| Axis signs enforced | 5,773 | 214 | 0 | 211 | 416 |
| Mixed signs back-projected | 5,682 | 196 | 73 | 302 | 416 |

The 180 reversals broke 91 decisions on pairs containing the truth. The rest were already missing the correct alternative. At site 215 in the first original, the target numeral **6** was absent from a pair containing a quotation mark and **2**. A correct sign test for that pair still returned **2**. Better estimation of that sign cannot help. This suggests testing which additional alternatives should receive measurements and how to represent uncertainty off the measured axes.

The direct axis rule exceeds the mixed rule by 1.422 percentage points, paired 95% limits [0.844, 1.969], simultaneous [0.734, 2.078]. The gain against ignoring those bits is 3.344 [2.219, 4.313]. [Resampling](sketch_axes_report.py) uses 10,000 paired draws of the five source quartets, seed 78511 and three contrasts. Both measured alternatives preserve both local supporting fragments on 20/20 reads. The ignored-bit baseline still pays for the 64 bits. It does not represent the strongest use of that space. These comparisons concern the geometry of the observations on seen examples. Neither is evidence for a differential equation.
