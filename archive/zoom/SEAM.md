# Can we fit a memory for what happens when the user starts typing?

A story is available when we save the attention memory. The words of the next question are unknown. Even if a smaller bank gives exactly the same output on the existing story, it can compete differently with the question. A bank missing half the mass may let the answer choices drown out the evidence. The problem also affects the [joining of books](evidence/TANGENTS.md).

[Mechanism](FOLIO.md) · [Earlier algebra](THEORY.md#564-one-potential-per-internal-attention-head-with-an-exact-external-memory) · [Calibration](ORBIT.md)

## Scientific questions

1. Suppose the log mass difference at a known query cannot be removed. Does preserving the old response exactly give the best guarantee against *all* new words? Compute the optimal unrestricted replacement response for external values in a Euclidean ball. Give a separate test for the actual vector produced using the shared memory. The optimum without sharing the values between queries may be unattainable.
2. With selected keys held fixed, which errors can be made small by a better choice of weights and values? Give a sharp result for the mixing probabilities alone. Identify the optimization class of the joint worst-case problem. Relate adding entries to improving the best possible error.
3. Many different external strengths can occur. Can we train a compact reader against that whole range with the same size linear solve used for one strength? Compare the result with the old objective and an ordinary finite sample of mixture strengths. Give a counterexample to any transfer guarantee that depends on the wrong distribution of outside context.

## Engineering test

Hold the original attention heads, queries, retained positions and log weights fixed when testing the new values. The front and back edges are kept intact in the physical memory. Compare fitting with those edges inside the known story and treating them as part of the unknown outside. Test on a physical model and measure actual new questions separately from artificial mixtures. The first-layer experiment can use the same four [training stories](ORBIT-FIRST.md). It can test local error, never answer quality.

[Attention Matching](https://arxiv.org/abs/2602.16284) motivates fitting mass and values. [Beyond Sparse Weights](https://arxiv.org/abs/2608.21541) analyzes missing value contributions. [RefineKV](https://arxiv.org/abs/2611.28171) uses attention-error bounds for adaptive access. The comparisons here concern a fixed head and a fixed query. During real inference the query itself may already have changed. The new words need not give the outside vector or the weight distribution used during fitting. A fit without a second model call can still be expensive to construct.
