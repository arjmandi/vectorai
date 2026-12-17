# When can the reader stop after scoring just one answer?

[Study plan](../OLIVE.md) · [Proof](../THEORY.md#891-the-exact-peak-needed-to-stop-given-the-answer-length) · [Rational calculations](../src/olive.py) · [Exhaustive cases](../results/olive_triples.csv) · [Larger laws](../results/olive_laws.csv)

**Sometimes one probability and a list of possible answer lengths suffice.** Suppose a single word has 55% of the probability of being the answer. Every other possibility is 30 words long. The best expected word F1 answer is already determined, even without seeing those other words. The sharp cutoff is $31/61$, or 50.82%. This is a guarantee about expected word overlap under the supplied distribution. The actual answer can still be one of the alternatives.

## One decision at four levels of detail

The proposed answer is a nonempty multiset, so changing word order has no effect. Count all occurrences including repetitions. Pool the probability of every source interval with exactly that multiset. If any answers normalize to empty, condition on nonempty answers. The empty mass contributes zero to every score. If all answers normalize to empty, all choices tie.

| Available information in the example | Probability strictly above this value forces a unique winning bag |
|---|---:|
| A common threshold for all possible lengths | 80.00% |
| Maximum answer length is 30 | 79.19% |
| Candidate length is one | 66.67% |
| Every alternative has length 30 | 50.82% |

The [length calculation](../THEORY.md#892-an-optimal-test-with-only-the-length-law-of-the-remaining-answers) considers a rival of the same length and every possible extension. Evaluate each rival against the **whole** length distribution. One competitor must do better on average. A fresh word repeated in the competing answer and in every alternative reference attains the upper bound. This proves sharpness for unrestricted multisets. A real passage can rule out those particular phrases. An equality guarantees an optimum, but we require a strict test before stopping so that ordinary tie rules can be preserved.

## Checks and limitations

Across caps one through five, exhaustive enumeration covered **2,301,992** ordered triples of a proposed bag, a distinct competing bag and a possible reference, using four words with repetitions. For every combination of candidate length, extension and true length considered by the bound, at least one triple attained equality. A separate exact comparison on **6,524** synthetic distributions through length 30 maximized over every possible overlap count and rival length. The sharp formula agreed in every case. We also tested equality and values one integer step to either side.

At cap 30, the distribution test reduced the threshold relative to knowing the candidate length in 3,300 of 3,330 constructed cases. Its median was 67.08%. The test cases deliberately include point masses and uneven distributions. This frequency does not estimate how often a real reader will stop. The probabilities, grouping and length histogram still have to be computed. [The decoding trial](../PLUM.md) measures the additional work, stopping rate and human reference scores separately.
