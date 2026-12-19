# Can early and late changes be distinguished with only three readings?

[Scientific question](../PALMETTO.md) · [Proof](../THEORY.md#1030-can-a-direct-reader-reproduce-the-order-of-three-observations) · [Numerical audit](../results/palmetto_inputs.csv) · [Estimators](../PALMETTO-FIT.md) · [Decision rule](../PALMETTO-GRADE.md)

**Yes. The same information is available to a direct quadratic predictor.** The relevant experiment is whether a particular way of sharing information across successive readings helps the model learn the right answer.

## A simple check

Imagine that two readers begin uncertain. On seeing a short passage, the first becomes confident, then the second becomes confident before both return to uncertainty. Reverse the order of the two readers. Their endpoints are unchanged and the two paths enclose opposite signed areas. A [test with this construction](../tests/test_palmetto.py) gives +1 and −1 for twice the area. An order-independent interaction gives the same result on both paths.

The three-step case has a strong control. Multiply the stored question-only responses, the first nonempty reading, the previous distinct reading and the latest response in pairs. A fixed sum and difference of those products reproduces every area. The formula works even when the previous reading and the first reading coincide. It can fail with four or more distinct member readings. The [derivation](../THEORY.md#1030-can-a-direct-reader-reproduce-the-order-of-three-observations) gives a counterexample.

## What was measured?

The experiment uses the [earlier six streams](../src/lavender.py) with the two canonical first readers, plus the [five new English readers](LOBELIA.md). For each stream take the two differences from the score of “don't know.” One more coordinate gives the number of source words displayed, divided by 224. The 23 coordinates yield 253 unordered pairs. For each pair we compute its signed area. The number of score columns does not equal the number of neural passes. Several earlier scores use the same frozen large-reader measurement. Predictions use the existing outputs. The richer model must be charged for obtaining them if timed.

| Panel | Questions | Distinct presentations within requests, including blanks | Repeats skipped | Largest absolute discrepancy from direct integration |
|---|---:|---:|---:|---:|
| Development | 1,110 | 3,881 | 559 | $3.78\times10^{-15}$ or less |
| Comparison | 7,240 | 25,109 | 3,851 | $3.56\times10^{-15}$ or less |

These checks were performed on raw and bounded coordinates. On both panels the discrepancy from the history polynomial was below $3.56\times10^{-15}$. Reversing the order of requests and replacing each future suffix with unchanged views reproduced every preceding feature exactly. All seven representations left every repeated display unchanged. At 48 words, 7,226 of 7,240 test requests already showed a nonzero signed area, counting the question as an initial observation. Having a signal is not evidence that it is useful for answering.

The whole [input-only procedure](../experiments/palmetto_inputs.py) reproduced in a second process. It used the development scale to check the coordinate identities on both panels. The model-selection calculation re-estimates that scale inside each fitting fold.
