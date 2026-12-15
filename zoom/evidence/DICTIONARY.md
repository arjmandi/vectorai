# Can a single equation cover the whole book?

**Yes, for a specified question and a known representation of each paragraph.** We built an exact equation that suppresses themes repeated throughout a book. One of its strengths is that we can answer it without storing a dense paragraph-by-paragraph grid. Its main limitation is that finding rare themes and finding relevant evidence are different objectives.

[Design](../DICTIONARY.md) · [Frozen choices](../DICTIONARY-FIT.md) · [Input files](../experiments/dictionary_files.json) · [Proof and numerical bounds](../THEORY.md#154-a-potential-on-the-entire-edition-without-a-paragraph-by-paragraph-matrix)

## The equation

Put a unit vector for each represented paragraph in a row of $D$. Let $q$ represent a question in the same word table. A row is zero if there is no usable word. For a nonzero book put $\rho=\|D\|_2^2$. The vector $s$ contains one score per paragraph.

$$
s(0)=Dq,\qquad \dot s=-DD^\top s/\rho.
$$

This is the downhill field of $\|D^\top s\|^2/(2\rho)$. If $D^\top D/\rho=U\operatorname{diag}(r)U^\top$, the solution at any time is

$$
s(t)=DU\operatorname{diag}(\exp(-tr))U^\top q.
$$

A component with a large $r$ fades quickly. Precomputing the small basis once costs storage for $d^2$ entries in addition to the $md$ paragraph coordinates, where $m$ is the number of paragraphs and $d$ the vector width. A new question costs $O(d^2+md)$ operations at one time. The source addresses still refer to exact text. Two sentences that collapse to the same static mean stay indistinguishable to this calculation. Position and order need their own signals.

## How much information did it expose?

We gave each question its book. Sixteen titles supplied training data and eight were used for selection. Results average the 1,861 gradeable requests within each of 19 other titles, then give titles equal weight. Each cell measures the share with **all** marked paragraphs found. In the third column stop at the first paragraph that would exceed 1,024 words, with at most 32 paragraphs. The mean gives the three tasks equal weight.

| Reader | First 8 | First 32 | 1,024 words | Mean |
|---|---:|---:|---:|---:|
| BM25 | 25.26% | 35.65% | 27.88% | 29.60% |
| Static SSE v2 | 12.75% | 22.28% | 18.08% | 17.71% |
| Same table at time 16 | 15.13% | 25.68% | 22.29% | 21.03% |
| Same table at time 256 | 10.03% | 14.67% | 12.79% | 12.49% |
| Learned lexical | 31.35% | 41.36% | 31.34% | 34.68% |
| Fitted direct projections and local groups | 34.48% | 47.04% | 35.53% | 39.01% |
| Same with six observations of the field | 34.66% | 47.44% | 35.60% | 39.23% |
| Earlier contextual reader | 38.26% | 48.91% | 39.50% | 42.22% |

[Scores](../results/dictionary_test.csv) · [Paired title intervals](../results/dictionary_test_diff.csv) · [Development selection](../results/dictionary_choices_winners.csv)

The selected field combination improved the three-view mean by **4.55 points** [3.41, 5.67] over the lexical model. With matching projections and local information the gain narrowed to **0.22** [−0.24, 0.67]. It trailed the previous contextual reader by **2.99** [1.83, 4.11]. The field alone initially helped the weak table, but its long-time limit suppresses the signal. The experiment used 0.25, 1, 4, 16, 64 and 256 as observation times. These are changes to the question we ask the field, distinct from using a finer numerical solver.

Our [implementation check](../results/dictionary_parity.csv) compared 13,545 pairs for each of four public static models. The largest absolute deviation was below 0.0000034. The learned comparison used the same fused shortlist of 512, with 80.50% complete evidence before ranking. No order within that list can recover a paragraph that is absent.

## What about a reader changing levels?

A separate [selection](../results/dictionary_views.csv) allows skipping an item that will not fit. The chosen direct reader learned from both annotations and an earlier model. It recovered 36.63% on the single 1,024-word display and 31.88% averaged across four nested levels. The richer field reader scored 35.87% and 31.55%. The [paired differences](../results/dictionary_views_diff.csv) both include zero. A contextual blend achieved 42.91% and 37.93%.

The bottleneck was how much context the writer retained. We tested [paid paragraph checks](SWIFT.md), [where clues occur together](COINCIDENCE.md), [joint semantic matches](CLUES.md) and [what transfers beyond these books](NANOBEIR.md). Service times appear in those tests, separately from training or mathematical estimates.
