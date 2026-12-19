# Can attention point directly to the passage?

**It can return a source probability exactly and still point in the wrong direction.** On four complete novels the ordinary attention mass put a marked paragraph among the first three for **8 of 406 questions**. Comparing the question and passage through the same value projection found **322**. An earlier trained reranker found **368**. None of these readers was good at assembling four pieces of evidence.

[Plan](../BEARINGS.md) · [Earlier failure with averaged outputs](TANGENTS.md) · [Source derivative](../THEORY.md#411-a-gradient-for-an-exact-source-address) · [Selection on two different books](../results/bearings_pick.csv) · [All 312 comparisons](../results/bearings_quality.csv) · [Paired results](../results/bearings_pairs.csv)

## What is the gradient of an address?

Give each paragraph its own variable. Add that variable to every token score inside the paragraph. Differentiate the log of the sum of all exponentiated scores with respect to the variable. The answer is exactly the total attention probability in that paragraph. We can compute the entire gradient from ordinary offsets. It gives the same answer as replacing each value vector by a one-hot source identifier. It restores a location channel that an unaddressed attention operation does not require.

In the first version the scores are still the last MiniLM layer's original Q and K dot products, extrapolated to all positions in a book. Its 12 heads were trained as part of a local encoder. We gave them queries and keys from different texts. Assigning more mass to a paragraph under this new operation does not imply it is relevant. At the native scale, even a uniform distribution would point to long paragraphs. The first eight choices averaged **3,851 words**.

The second version uses the same feature for each side, treating each token's 384 coordinates as one vector. In the chosen version those are the original **V projections**, normalized. For each question token and paragraph, compute the log mean of exponentiated cosine scores, scaled by a common strength. Average across question tokens, weighting rarer tokens more heavily. This is the [integral of a score along an attention trajectory](../THEORY.md#412-what-the-strength-parameter-can-and-cannot-recover). It also has a cheap direct formula. It changes what similarities mean, not the numerical precision of a fixed field.

## How did the choice transfer?

We tried 306 rules and controls on the 72 existing *Alice* and *Oz* questions. Native attention mass had no hits at three. The best native all-head choice found one, the expanded set including centering and single heads found four, the chosen tied V rule found 54, and the hidden-state maximum found 53. Pooled hidden states found 42. We locked the choices before measuring them on **9,058 paragraphs and 406 questions** across *Sense and Sensibility*, *The Adventures of Sherlock Holmes*, *This Side of Paradise* and *Anne of Green Gables*. All 406 had strict evidence matches. This is a question-weighted result. The four books and the original control outcomes were known from other tasks.

| Reader | Any at 3 | All at 8 | Fraction at 8 | All at 32 | Words at 8 |
|---|---:|---:|---:|---:|---:|
| Original Q and K, mass | 1.97% | 0.74% | 1.81% | 1.48% | 3,851 |
| Selected Q and K, all heads | 2.71% | 0.49% | 1.70% | 1.48% | 2,298 |
| Selected from expanded set | 2.71% | 0.99% | 2.40% | 1.97% | 3,277 |
| Mean hidden cosine | 57.14% | 19.95% | 41.07% | 33.74% | 758 |
| BM25 | 70.20% | 25.62% | 48.77% | 36.45% | 666 |
| **Selected V, finite strength** | **79.31%** | **34.48%** | **58.99%** | **44.83%** | **747** |
| Selected hidden, maximum | 82.27% | 33.25% | 59.17% | 46.31% | 1,364 |
| Selected hidden, finite strength | 83.25% | 33.99% | 59.75% | 46.55% | 1,324 |
| Earlier BGE | 62.56% | 22.91% | 46.20% | 36.95% | 776 |
| Earlier late interaction | 86.70% | 35.71% | 60.92% | 47.04% | 1,072 |
| Earlier hybrid | 88.42% | 37.19% | 62.64% | 50.00% | 919 |
| Earlier learned reranker | 90.64% | 40.15% | 66.09% | 50.00% | 1,011 |

The paired gain over the expanded Q and K rule was +76.60 points [70.20, 82.51] for any evidence at three, and +33.50 [27.09, 39.90] for all at eight. Against the chosen hidden-state maximum the corresponding differences were **−2.96 [−8.01, 1.97]** and **+1.23 [−2.46, 4.93]**. We cannot distinguish those latter choices on either measure. The chosen V reader displayed 45% fewer words on average at eight. It would take a separate comparison at equal word limits to establish a display advantage. Intervals use 20,000 paired draws of questions within each title and a Bonferroni correction across eight contrasts. They cannot establish transfer across titles.

## Strength changes both the ranking and its cost

Keep the V geometry and the question weights fixed. With zero strength, a mean, the reader recovered every source at eight for only 2.22% of questions. At the selected strength of 0.5 it reached 34.48%. At strength 1 it reached 35.22% with **1,157** words. At the maximum limit it fell to 28.82% with **2,029** words. The score for any one candidate increases with strength. Its rank relative to other candidates can fall. We did not change our selection to the best test strength.

For the 105 four-source questions, the chosen V rule located at least one source in three for 83 questions, all four in eight for **one**, and all four in 32 for seven. The trained comparison achieved 99, three and five respectively. The reader can often identify the scene. The missing information is which other passages are needed.

## How large was the calculation?

We compared each question only with its supplied title. Across the four books we evaluated **1,494,995,098** token pairs per tied feature, and **17,939,941,176** head-specific pairs in each of the two cross-projection experiments. The 537,196 source positions and 10,912 question-token rows were obtained from the same pretrained encoder. Every regenerated K and V source projection, question Q and stored hidden-state mean agreed after the specified rounding. The [work log](../results/bearings_work_test.csv) records a 41.3 second V sweep and a 224.6 second native sweep, on one CPU thread with other jobs present. These computations include different numbers of heads and multiple scales and rankings. The earlier learned controls reused saved results. No live throughput ratio follows.

The [next test](../COMPASS.md) attempts to retain this passage response after removing its original token vectors. Other [published work on retrieval heads and token matching](../BEARINGS.md#related-evidence) uses different supervision, context and architecture. The weak native result here concerns this particular extrapolation of one frozen layer.
