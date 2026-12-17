# Can a single table of words replace a contextual book model?

[Design](../RADIAL.md) · [Derivation](../THEORY.md#819-a-position-field-with-a-frozen-vocabulary) · [Preparation and verification](../results/radial_lists.csv) · [All ranks](../results/radial_retrieval.csv) · [Paired changes](../results/radial_differences.csv) · [Reading the retrieved text](RADIAL-VIEWS.md)

**We can exactly query the same static representation using far less storage. The contextual reader still retrieves more evidence.** On 60 books with 1,800 questions the best static fusion placed a complete supporting quotation in the first passage 1,025 times. The contextual fusion managed 1,125. The repeated gap in this test was much larger than the rounding error in the field.

## What does the equation contain?

Take a passage such as *The key to the library was under the clock.* The word table alone gives the same direction to *key* wherever it occurs. To give each position its own context we add a decaying contribution from every nearby word in the passage. The word at the current position has unit weight. Each step multiplies a contribution by $\rho$. The cosine against a new question gives a score at that position.

The [Lattice checkpoint](https://huggingface.co/erikkaum/lattice-retrieval/tree/0925206b12cddc454956c2fb3207a0285bf12701) supplies 30,522 learned vectors with 1,024 coordinates. The [authors](https://huggingface.co/blog/erikkaum/lattice-blog) describe their fixed lookup and mean pooling. We keep the original sequence of word-piece IDs and map the pieces onto the whitespace words. Let $v_i$ be the sum of those vectors for word $i$ and use a separate line for each passage. The representation is a set of sources in the differential equation
$$
 (1-t^2\partial_x^2)H_t(x)=2t\sum_i v_i\,\delta(x-i).
$$
Decay at both ends determines a unique solution with $\rho=\exp(-1/t)$. At integer addresses it takes one pass from each end. For a normalized query $q$, replace the entire vocabulary by the scalars $q^\top v_i$ before integrating. The resulting projections divided by precomputed norms give the same cosines in exact arithmetic. The AI supplies the vocabulary. The [solver](../native/radial.cpp) is numerical and deterministic. No image is generated.

Compare with a flat sum over radii 12, 32 and 80 words. Match each width's averaging of independent noise, giving $t$ approximately 6.28, 16.26 and 40.25 words. That fixes smoothing strength by a specified criterion. It leaves content and boundary effects free to differ. The region readout takes the maximum in its core. Two passages containing the same words in different orders can have different scores. Reversing a passage with a symmetric response can also leave its maximum unchanged. The [counterexample](../THEORY.md#822-what-extra-positions-can-reveal) shows why even unlimited resolution need not recover the sentence.

## What did a more precise computation buy?

All 100 books contain 12,083,122 words and 16,009,110 pieces. We retokenized every one of the 144,100 local regions to check that its IDs matched the range in its passage. We then checked all 5,430,510 question-to-region or question-to-passage cosines. The maximum absolute discrepancy between the two calculations was below $1.14\times10^{-14}$. **No rank changed.** For the six local filters, we independently evaluated all words in four regions of each book using dense matrices. The resulting 72,000 maximum values agreed to within $5\times10^{-15}$. One winning position moved on a numerical tie. Those independent region checks are a sample of the spatial field.

| Additional data and processing | All 100 books | 60 evaluation books |
|---|---:|---:|
| Direct 64-bit vectors for whole passages and regions | 1,482.89 MB | 972.28 MB |
| Alternative vocabulary IDs, word pointers and region lengths in vector space | 116.68 MB | 76.39 MB |
| Extra norms for **six** spatial filters | 579.99 MB | 378.79 MB |
| Tokenization and direct region preparation | 28.84 s | 18.82 s |
| Extra preparation for six spatial filters | 145.33 s | 94.70 s |
| Direct region matrix products | 0.099 s | 0.065 s |
| Vocabulary projection and scalar region sums | 1.316 s | 0.823 s |
| Six spatial filters given the projections | 7.79 s | 5.08 s |

These are separate components of an offline verification run. The two region methods use the same shared 125.02 MB weight file, plus tokenizer. Original words and the common indexes are outside the table. The factor of 12.71 on the first two lines concerns 64-bit region payload. A 16-bit copy of those same direct vectors would occupy 370.72 MB for all 100 books, with separate accuracy questions. Including all six norm arrays already exceeds that. The earlier smaller-dimensional contextual index held 91.15 MB of vectors on the 60 books. Static regions alone are quick to prepare, but the scalar calculations were slower to query than an optimized matrix multiply.

## Which signal found the passage?

Each number counts questions whose complete lowercased target occurred in a single retrieved passage within the limit. The question identifies its book. All 299 unavailable targets remain in the denominator of 1,800.

| Ranking on the 60 books | At 1 | At 5 | At 20 |
|---|---:|---:|---:|
| BM25 on passages | 1,004 | 1,313 | 1,416 |
| Pair field alone | 1,012 | 1,294 | 1,425 |
| BM25 and static cosines at two levels | 939 | 1,315 | 1,427 |
| Add the pair field | **1,025** | **1,344** | 1,440 |
| Also add the three flat maxima | 948 | 1,290 | 1,438 |
| Instead add the three decaying maxima | 963 | 1,304 | **1,441** |
| Earlier contextual fusion | 1,125 | 1,385 | 1,463 |
| Contextual fusion with several neural rerankers | 1,215 | 1,423 | 1,463 |

For a single static score, moving from a whole-passage average to the widest exponential peak improved first hits from 604 to 760. The best isolated flat result was 711. Combining all signals with an equal rank weight for each gave a different answer. At rank one, the smooth field gained 58 and lost 43 against its matched flat control, **+0.83 points [−0.50, +2.17]**. Against the pair fusion without these three extra signals, it gained 61 and lost 123, **−3.44 [−5.28, −1.67]**. The simpler pair fusion was **5.56 points below** its contextual counterpart [−7.11, −4.00]. Intervals use 10,000 paired book resamples with seed 201235. They apply to each named comparison.

Across the [32 proposed regions](../results/radial_coverage.csv), the correct midpoint was present for 1,364 of the 1,501 recoverable questions with the pair fusion, 1,333 with the flat version and 1,346 with the decaying version. The next test lets the reader inspect those candidates and choose the words. It can change the ranking, and an excerpt can extend beyond a core. The counts above alone do not set a strict ceiling on that task.
