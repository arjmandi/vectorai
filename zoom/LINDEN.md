# Can skipped words still explain what survives?

[Acceptance tests](GOALS-UPDATE.md) · [Earlier context selection](evidence/PINE.md) · [Final message](evidence/POPLAR.md) · [Measured time](evidence/HEMLOCK.md) · [Cost barrier](evidence/QUEUE-LIVE.md)

## The obstacle

A reader can recover both endpoints and still change a correct answer by discarding a qualifier. Keeping the original keys of every discarded word at all layers cost a large extra index and did not outperform the [adapted reader](evidence/ASPEN.md). A [joint source and answer predictor](evidence/SUMAC.md) still fell short on the actual words. Give a trained joint reader some of the information in the **already stored retrieval representation** while updating only a subset of its rows. Preserve the actual word addresses, including holes. Never let a generated word enter the answer.

[DeFormer](https://aclanthology.org/2020.acl-main.411/) and [Decoupled Transformer](https://arxiv.org/abs/2108.02765) separate input and cross components for question answering. [Layer-wise token compression](https://arxiv.org/abs/2605.20683) studies cross-encoder document ranking. [EnComp](https://aclanthology.org/2026.aacl-long.39/) uses a lighter encoder for sentence pruning. They motivate comparing public design choices. None of their reported times or rankings is a substitute for the matched local service. Here we retain two existing position cuts, ask how to recover material in the gaps and compare to those same cuts with additional training but no gap information.

## Proposed state

At a fixed question and acquisition, let the forecast select wordpieces that receive each block of joint updates. The index supplies a 160-component vector at each passage position, already used in MAPLE. No reference answer, query-specific full attention or new model pass is permitted to produce that vector. Use the same vocabulary, full original coordinates, 384-token input limit and 30-token legal answer span as before. Charge the relevant code at write time and every subsequent access. Distinguish these stored vectors from the exact source text.

Use the Laplace operator of the passage path. Each omitted word is a source. The nearest surviving positions are absorbing boundaries. Integrate the accumulated flux to the left and right. Apply zero outward flux at each physical end of the passage. Build at every surviving word its own stored code, the mean received from either side separately and the two received masses. Integrate open gaps analytically. Give no flux to padding, question markers or other passages. Do this at the entrance to each of two blocks. The latter uses the **original** code on the original positions again. This is a linear equation conditioned on the current active set. The neural reader learns to use the result. Prove conservation and the first moment on interior gaps and test against an independent linear system.

## Comparison

1. **Scientific.** Is the predicted effect specific to the distance-dependent solution? Match stored inputs, parameter count and training in an ordinary equal division between bordering survivors and an ordinary nearest-neighbor assignment. All three are direct closed forms. Do not equate solving an equation with an advantage over its closed form.
2. **Architectural.** Does passing the hidden context improve the adapted twelve-layer reader over an otherwise identical additional fit with no such message? Compare the previous weights as well. Keep POPLAR's last key/value transmission at both cuts. Compare endpoint losses, exact words, F1, source accuracy, work and overhead. Change nothing about the identity or visibility of a paid address.
3. **Engineering.** Test the cost of obtaining useful answers, including computation that exploits the original text, model forecasts and all steps to return a quotation. A test supplied with a marked paragraph and a rival is only diagnostic. Preserve the need for real unmarked ranked collections, controller and full pipeline. A fixed subroutine improvement cannot discharge that obligation.

Use the existing training pairs exclusively. Pilot training numerics and deterministic reduction before committing compute. Seal the schedule, controls and selection before fitting. The primary supplied-candidate test will use one quarter of passage updates. Keep the original tune and check denominators and comparisons. Include 10,000 paired article resamples with strongest alternative reselected per draw. State the cost of any approximation. Prior exposure to this panel makes this study exploratory.
