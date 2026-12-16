# Why preserving the book's answer alone can hurt the next question

A compact memory has two jobs. It must return useful information from the book, and it must give that information the right weight when the reader introduces new words. **The best replacement for an isolated book can be a poor replacement for a book in use.** A smaller example also shows exactly how much information can disappear when the number of available answers is reduced.

[Questions](../SEAM.md) · [Test design](../SEAM-CHECK.md) · [Proofs](../THEORY.md#579-the-best-replacement-when-one-response-must-survive-all-possible-continuations) · [Reproduce](../REPRODUCE.md#fo-check-a-replacement-against-every-outside-share)

## A worked example

The full story alone returns 1. Its replacement puts four times as much mass on the story as it should. For the same internal query, the new words can take any share of the original total and give any answer from −1 to 1. Compare three ways to set the replacement answer before the question arrives.

| Objective | Value stored | Worst absolute error | Mean squared error | Squared error if no new words |
|---|---:|---:|---:|---:|
| Preserve the original value | 1 | 0.666666–0.666667 | 0.11468 | **0** |
| Minimize worst error | 0.590635 | **0.409364–0.409365** | 0.08762 | 0.16758 |
| Minimize mean squared error | 0.738250 | 0.498283–0.498284 | **0.07500** | 0.06851 |

These [worst-error brackets](../results/seam_continuation.csv) use **rational arithmetic over the entire interval**, after rounding each value to six decimal places. Two polynomial sign tests suffice, even for vector responses. The means use a uniform outside fraction and equal probability of −1 and 1. Different traffic can reverse the ranking. The first two columns of errors measure different things and have different units.

The [mean-error result](../THEORY.md#582-fit-against-a-continuum-of-future-questions-with-one-value-solve) has a practical use. A continuum of possible outside strengths requires only two moments. The same number of regression rows suffices as when fitting one isolated response per internal query. The [worst case](../THEORY.md#580-a-finite-check-for-every-outside-share-including-when-values-are-shared) is harder. When several probes have to draw from the same few values, their individual best responses may be incompatible.

## What if we could sample the field at any resolution?

Suppose there are 128 distinct questions. In this example each wants its own address with probability .99, plus an equal share of the remaining .01. The response is a vector giving credit to every address. We gave the writer two different freedoms.

| Available entries | Best possible worst share error using original keys | Best possible worst response error using arbitrary keys and values |
|---:|---:|---:|
| 1 | 0.82774 | 0.98613 |
| 32 | 0.63395 | 0.85737 |
| 64 | 0.57947 | 0.70004 |
| 127 | 0.52020 | 0.08750 |
| 128 | 0 | 0 |

In the middle column, adjust every weight arbitrarily and compare how much of a future mixture the book receives. Any missing address can be the one that matters. In the last column, even inventing an entirely new set of keys and values cannot place an answer vector outside the affine space spanned by the values. The response error is a Euclidean distance. We proved [both bounds](../THEORY.md#583-a-memory-where-the-last-omitted-location-matters). The second can be attained while preserving the original mass, so it remains valid after adding arbitrary outside words. It allows unusually large values. In our 127-entry construction the largest value norm was 56.17, versus one originally.

We [built 19 small examples](../results/seam_scale.csv) with 4 through 128 addresses. A linear program for the middle column agreed with the formula to within $1.1\times10^{-10}$. A direct construction of replacement keys and values for the last column agreed to within $4.7\times10^{-14}$, with maximum mass error below $1.3\times10^{-14}$.

At 1,048,576 addresses a worst response error of .01 requires at least 1,048,470 entries in this family. At 1,073,741,824 it requires 1,073,632,270. Those are **analytic examples**. The large matrices were never allocated. Here the answer dimension grows with the number of questions. A natural-language book may have highly correlated answers. The particular probability rule is itself easy to write down. This result limits the specified fixed-value mixture representation, with no universal claim about other data structures, language models or compression.
