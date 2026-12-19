# Can we restore one attention operation without changing the controls?

[Scientific hypothesis](../HORNBEAM.md) · [Reading plan](../HORNBEAM-READ.md) · [Grading plan](../HORNBEAM-GRADE.md) · [Derivation](../THEORY.md#1029-how-much-can-interpolation-repair-in-one-round-of-attention) · [Numerical probes](../results/hornbeam_probe.csv)

**The attention calculation passed the specified checks.** Half-precision arithmetic did change many confidence scores even when the new words were hidden. Retain the masked operation as a separate competitor.

## What was restored?

The expensive reader normally lets every surviving query, including the question, listen only to surviving words after a cut. We brought the missing words back as senders for one update. A sender uses its earlier passage-only state plus a correction inferred from the live words on either side. The [harmonic extension](../src/hornbeam.py) minimizes squared differences between neighbors while agreeing with the observed corrections. The larger matrix is put back in the original word order. An omitted word can transmit but still cannot be selected as an answer endpoint.

The proof bounds the error of this one update in terms of hidden-state error, key and value projections and query norm. It does not bound the eventual decoded answer. Sensitivity can be especially severe at nearly tied decisions.

## Does the matrix implement the intended operation?

We repeated the same four real fitting-panel pairs at both rates and all five depths, promoting the stored model parameters to single precision for this check only. The largest observed absolute errors were as follows.

| Independent check | Largest absolute difference |
|---|---:|
| All interpolation rules against double-precision arrays | $3.04\times10^{-7}$ or less |
| Enlarged masked layout against the original attention layout | $4.30\times10^{-6}$ or less |
| Perturb all additional hidden keys and values under the mask | 0 |
| Explicit head-by-head softmax, all new words visible | $4.01\times10^{-6}$ or less |
| Explicit head-by-head softmax, new words hidden | $1.79\times10^{-6}$ or less |

The threshold was 0.003. The initial comparison routine sent an error string to a helper that took only the condition. After correcting that call, the full measurement table was byte-identical to the first calculation. It also reproduced in a new process.

## What changes with half precision?

The [small run](../results/hornbeam_pilot_reads.csv) used 16 questions with two supplied passages each. All 128 original control decisions replayed exactly, including their scores. At each depth the [pilot bank](../results/hornbeam_pilot_stores.csv) contained only the 32 passages requested, with 4,386 wordpiece states in 3,368,448 bytes. This smaller bank is a numerical test. The complete comparison includes all passages even if unused.

With all seven interventions, two rates and five insertion points, the [2,240 pair responses](../results/hornbeam_pilot_work.csv) repeated exactly. In the 320 pair responses when the additional words were hidden, 154 changed a score relative to the original layout. The largest change was 0.025390625. None changed the endpoints on this small run. The same stability on the full comparison cannot be assumed.

The study uses paired inputs with the true source supplied alongside a distractor. Neither a reduced arithmetic count nor any elapsed time on this experiment qualifies as a measured complete service cost.
