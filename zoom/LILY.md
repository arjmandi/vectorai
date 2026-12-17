# Can we monitor the value of an answer by predicting its words?

[Observed answer changes](evidence/CUBE.md) · [Earlier selection](evidence/JURY.md) · [Why a guarantee against every possible reference fails](evidence/DAMAGE.md) · [Goals](GOALS-UPDATE.md)

The earlier reader selected a reply by predicting the whole grade, comparing pairs of replies or enforcing bounds on pairwise gains. With four passages provided its strongest projected difference estimate reached 31.10 F1. With search the best individual-score estimate reached 33.72. This is a new **exploratory** test on those same requests. Estimate a property shared by *all* available replies and compare them as a set, using only observations already paid for.

## The object to predict

Represent repeated tokens by occurrence indicators. For example, two copies of a token contribute the first and second occurrence, in every answer in which they appear. Order does not affect word F1. Write $a$ for a candidate length, $Y_u$ for the event that the reference contains occurrence $u$, and $L$ for the length of the reference. The best feasible answer under expected F1 maximizes

$$
\sum_{u\in A} V_u(a), \qquad
V_u(a) = 2\,\mathrm E\left[\frac{\mathbf 1_{Y_u}}{a+L}\mid \text{observations so far}\right].
$$

Score an empty reply or abstention zero. The random length and inclusion may be strongly related. Multiplying an estimated inclusion probability by a function of mean length can distort the answer ranking. The link to the [general F-measure maximizer](https://proceedings.neurips.cc/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html) is direct. Restrict the action to complete responses that have actually been obtained. Never print an arbitrary new bag to win the score.

For a fixed $u$, let $h_u(t)=\mathrm E[\mathbf 1_{Y_u}e^{-Lt}]$. Integrate the equation $z'_u(t)=2e^{-at}h_u(t)$ from zero initial state to infinite time. The resulting value is $V_u(a)$. Evaluate many lengths from a common finite record of moments, using a factorization of $1/(a+L)$. The [earlier visibility result](evidence/JASMINE.md) deals with a different measurement class. [Moussa](https://arxiv.org/abs/1909.06911) studies minimax relative separation of Cauchy kernels. No novelty claim for these general constructions.

## Tests

1. Give a stable finite recurrence and a uniform bound for integer candidate lengths. Compare lengths up to 128, 1,024 and a much larger stress case. Keep reference lengths unbounded. Check repeated tokens, zero references, abstentions, shared words, and random small joint distributions where all outcomes can be enumerated. Compare to interpolation on a length grid, exact direct summation and independence of length and token presence. Record approximation error and winner changes separately.
2. Keep the 1,366 searched questions and all 464 four-source cases in their original panels. Three observed replies on search. One, two, three and four supplied paragraphs along **all 24 orders** on the latter. Average over orders within a question. The 19 underlying works are the resampling units. The panels can share questions. Report them separately. Include original book order as an extra stress test. Record every model call per trajectory, counting repeated computation. No retrieval or speed claim.
3. At each prefix consider only replies obtained by that time, the question and those prompts. Never expose the zero-passage answer, a different order's replies, hidden documents or later observations. No fitted reference, grade, answer length or support label may enter predictions for its work. Hold out each work, including any overlapping questions, during fitting. Use training reference lengths only as targets. Report decisions versus the earlier full set of JURY alternatives, simple consensus and the newest answer, a matched direct grade model with the same evidence, and a predictive model estimating inclusion and length separately. Charge model training and selection separately from replayed generation time.
4. Freeze the learning rules, numerical representation, comparisons and prices of instability before fitting either panel. At least 10,000 paired whole-work resamples with strongest alternative reselected per draw. Report F1, declines, loss of a previous exact answer and available semantic diagnostics. An improvement in token F1 alone cannot certify a claim, entailment or a beneficial change in meaning. A decline in an intermediate score is not a lost displayed source word. This diagnostic studies answer revision separately from source retention.
