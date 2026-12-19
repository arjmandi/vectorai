# Can we choose which words need more of the model?

[Design](../PINE.md) · [Local forecast](MAPLE.md) · [Heat equation](../THEORY.md#871-diffusing-a-context-forecast-on-a-passage) · [Budget algorithm](OAK.md) · [Full results](../results/pine_summary.csv)

**Choosing context by predicted influence improved human answer F1. The short reader still missed our quality target.** At the quarter budget, F1 was 85.52 against 81.82 for a matched attention selector and 80.91 for a contiguous window. The gaps were 3.70 points [2.44, 5.09] and 4.61 [2.74, 6.41]. Both cleared the prespecified tests. Relative to the full reader's 89.20, it lost 3.68 [2.11, 5.23]. The allowed loss was one point. This is a question answering result on supplied candidate pairs, with no free access to the full reader's outputs during selection.

## Reading to three depths

One small model estimates where the full reader is likely to begin and end its answer, which context words affect that decision and which are particularly important late in the calculation. The equation spreads half of the context signal across neighboring words with four steps of diffusion. The [allocator](../src/pine.py) uses these estimates to decide which words to skip, which to process for the first six layers and which to process for all twelve. The question and three special tokens are always present. An answer must start and end at retained final positions, with at most 30 wordpieces of original text between its inclusive endpoints.

All 1,024 requests have an annotated paragraph and a highly ranked alternative. Every method sees both and has to choose one and return words from it. We grade the literal answer against human references. During training the selection had no access to the new requests. The articles are familiar SQuAD training material, and earlier experiments used these same candidate pairs. This is a controlled development comparison with one model fit.

| Reader and fraction of passage work | Answer F1 | Right paragraph | F1 given source | Input work | Work with padding |
|---|---:|---:|---:|---:|---:|
| Original full | 89.20 | 96.00 | 91.49 | 100% | 100% |
| Adapted full | 89.85 | 97.17 | 91.01 | 100% | 100% |
| Original, 1/8 | 70.95 | 84.47 | 77.97 | 20.83% | 29.40% |
| Adapted, 1/8 | 79.98 | 91.99 | 82.61 | 20.83% | 29.40% |
| Original, 1/4 | 79.71 | 90.53 | 84.43 | 32.14% | 42.26% |
| **Adapted, 1/4** | **85.52** | **95.31** | **86.83** | **32.14%** | **42.26%** |
| Original, 1/2 | 87.13 | 94.82 | 90.18 | 54.76% | 68.85% |
| Adapted, 1/2 | 88.67 | 96.58 | 90.14 | 54.76% | 68.85% |

A unit of input work is one input position processed by one layer. The full reader used 4,242,156 units and the quarter reader used 1,363,500. Each padded percentage uses the padded full reader as denominator. The larger share after padding and the cost of obtaining the forecast both matter for any speed claim. In the half-budget setting the observed F1 loss was only 0.53, but the paired interval for the difference was [−1.86, +0.92]. The source difference in the primary quarter comparison was −0.68 [−2.00, +0.72]. Neither meets the uncertainty requirement on all outcomes.

## Which part of the design mattered?

All of these use the **same adapted network** and the same number of input position–layers. Each comparison gives the primary method minus the named rule, using 10,000 paired article resamples over 48 articles. The two alternatives at the top were primary tests. The others help explain the outcome.

| Other quarter-budget selector | F1 | Difference | 95% interval |
|---|---:|---:|---:|
| Attention, matched first and last layer counts | 81.82 | +3.70 | +2.44 to +5.09 |
| Window with greatest predicted endpoint mass | 80.91 | +4.61 | +2.74 to +6.41 |
| Influence without heat diffusion | 85.14 | +0.38 | −0.48 to +1.28 |
| Nested order without exact repairs | 85.56 | −0.04 | −0.13 to +0.01 |
| Attention determines both words and layer counts | 81.92 | +3.60 | +1.85 to +5.48 |
| Same mixed priority throughout the network | 84.43 | +1.09 | +0.10 to +2.04 |
| Endpoints alone | 75.71 | +9.81 | +7.98 to +11.84 |

The strongest evidence supports using the predicted effect of context, especially when only a few words can survive. At one eighth, the gain over matched attention was 7.50 points. At one half it was 1.07. As a separate intervention at one quarter, adapting the weights improved F1 by 5.81 points. The measured benefit of diffusion over the original influence field remains uncertain. Exact integer repairs changed the allocation for 193 of 2,048 pairs, with no detectable gain. These intervals describe fixed trained systems and do not adjust all secondary comparisons. [Pairwise effects](../results/pine_differences.csv) · [Raw article counts](../results/pine_articles.csv)

The [fit](../results/pine_fit.csv) updated 21,294,338 weights, with frozen embeddings, over two passes of 74,546 pairs. It took 809.98 seconds including setup and validation. The selected checkpoint occupies 42,604,656 bytes. It was chosen on the separate tuning pairs. The [reader comparison](../results/pine_read.csv) recorded 102,400 passage decisions across 25 layouts and two models. These costs exclude producing the training labels and fitting the initial forecast. The [open retrieval experiment](../YEW.md) removes the supplied candidate pair.
