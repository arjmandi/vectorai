# Can one equation keep all the information we need?

[Question](../WALNUT.md) · [Proofs](../THEORY.md#885-a-field-that-answers-every-expected-word-overlap-query) · [Code](../src/walnut_risk.py) · [Numerical certificates](../results/walnut_certificates.csv)

**Yes, once we say which questions it must answer.** We can discard most of an arbitrary probability distribution over word combinations while preserving the answer to *every* expected word F1 request. Adding even one percent of a different overlap measure can force us to store all independent probabilities again for exact answers. The requirement for an approximate answer is much weaker.

## Two records with the same field

Imagine a reader choosing between two equally likely answers. In record A the possibilities are “red apple” and “green pear.” In record B they are “red pear” and “green apple.”

| Request about the possible answer | A | B |
|---|---:|---:|
| Probability of the word “red” | 1/2 | 1/2 |
| Probability of the word “apple” | 1/2 | 1/2 |
| Expected word F1 with “red apple” | 1/2 | 1/2 |
| Expected intersection over union with “red apple” | 1/2 | 1/3 |
| Probability that an apple is red, given an apple | 1 | 0 |

For F1 each of the two answers in B earns a half point for its one matching word. For intersection over union it earns a third because the two answers together contain three different words. The records agree on every expected word F1 request, including proposals longer or shorter than two words. One extra joint measurement suffices to tell these records apart. Drawing either original field more precisely cannot help.

## The equation and the memory

Store a probability for each answer length $b$, word and occurrence number. It is the chance that the answer has that length and contains at least that many copies of the word. Word order and spelling before normalization are outside this model. Start one coordinate at each stored probability. Let it decay at rate $b$. The query activates coordinates for its own words and their occurrences, decaying at the query length $a$.

The differential equation is the negative gradient of a weighted quadratic. Integrating twice the product of matching coordinates gives a factor $2/(a+b)$ for each occurrence that both answers contain. Summing yields the exact expected F1. The factor can also be evaluated directly. A second neural model can supply the initial probabilities. The derivation is valid for any such probabilities, including wrong ones. It does not use a model to paint an image of the vectors.

With at least three words in the vocabulary, the number of independent coordinates required for all these queries is **$VK(K+1)/2-1$** for vocabulary size $V$ and maximum length $K$. This is the exact minimum when the memory is an affine function of the input distribution. The decoder may be nonlinear. For 100 words and lengths up to 30 the number is **46,499**. The unrestricted distribution would have $2.612\times10^{29}$ possible bags and one fewer free probabilities. That difference is a dimension count. A neural model that generates outcomes from two short vectors never paid to store that unrestricted distribution.

## What happens as we add relations?

Retain probabilities involving up to $h$ distinct words jointly, with their occurrence thresholds and the answer length. The following errors are for **expected intersection over union**, in points out of 100. At each resolution the value is both achievable on every distribution and unavoidable on some distribution, even for nonlinear decoders. The vocabulary needs at least 60 words for our lower-bound construction with this length cap. The storage column counts an explicit dense representation for 100 words, including redundant entries. A sparse implementation can use fewer.

| Highest order $h$ | What the reader knows | Worst error, points | Error if only 1% of the score uses intersection over union | Dense entries |
|---:|---|---:|---:|---:|
| 0 | Length alone | 50.0000 | — | 30 |
| 1 | Occurrences of single words | 8.57864 | 0.08579 | 46,530 |
| 2 | Pairs | 1.47183 | 0.01472 | 22,296,780 |
| 3 | Triples | 0.25253 | 0.00253 | 5,110,187,280 |
| 4 | Groups of four | 0.04315 | 0.00043 | 671,369,448,255 |
| 5 | Groups of five | 0.00739 | 0.000074 | 56,104,139,961,375 |
| 30 | Complete combinations | 0 | 0 | Use the full law instead |

[All dimensions and tolerances](../results/walnut_cost.csv) · [Exact error as a function of length](../results/walnut_certificates.csv) · [Pairs of indistinguishable records](../results/walnut_extremes.csv)

For an arbitrary length limit a simple upper bound in points is $50(3-\sqrt8)^h$. At the finite cap of 30 the worst length need not be 30. At order one it was 29. At orders two and three it was 24. A high resolution is expensive because it needs more input information about joint occurrences. For the F1 part alone, order one is already exact.

## How we know a better decoder cannot recover more

For each pair of lengths, the overlap count is an integer. A polynomial of degree $h$ in that count can be averaged from the retained data. We computed the smallest possible maximum error on those integers. The check returns two objects.

1. A polynomial whose error never exceeds the stated radius.
2. Two possible answer distributions that agree on all retained entries but differ in their expected score by twice that radius. The same decoded number cannot be closer than the radius to both.

The [proof](../THEORY.md#888-what-does-one-extra-order-of-interaction-buy) constructs word distributions, including the terms for words outside the query. In [305 equal-length cases](../results/walnut_certificates.csv) we verified the polynomial coefficients, the two rational distributions, all required moments and the joint probabilities. We also tested [1,206 unequal-length cases](../results/walnut_grid.csv) with 214 exhaustive comparisons. All checks passed. In [33 complete small vocabularies](../results/walnut_rank.csv), the predicted matrix ranks held and all 4,611 exact expectations agreed. The maximum difference from evaluating the closed form in floating point was $1.12\times10^{-16}$ or less.

The F1 decomposition extends existing [set-based results](https://www.jmlr.org/papers/v15/waegeman14a.html) to repeated words. Related preprints analyze the ranks of [binary F1](https://arxiv.org/abs/2608.08399) and [Jaccard](https://arxiv.org/abs/2608.13549). Our specific application concerns uncertain word counts, the legal support and a tolerance chosen after encoding. [The real quotation test](ACORN.md) reduced the counts by only 1.20× after merging duplicate word bags. A document, its meaning and a probability law over answers to one question are three different objects. No guarantee here reconstructs a missing passage.
