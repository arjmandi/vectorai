# Rerun the affected language-model requests

[Diagnosis](TRIANGLE.md) · [Initial counts](results/triangle_counts.csv)

The shape scan identified 253 possible exposures in 151 separate chains. This follow-up compares the answers themselves. Complete it on the pinned version and device used to generate the original requests.

- Take every affected chain through its last possible exposure. Use the same input IDs, retained lengths, model, template, greedy decoding and token limits. The common history before its first flagged request is computed once with the pinned implementation. No generated token becomes part of a retained prompt.
- At the first affected request trim to the same retained positions and take two views of that exact state. Each view is a fresh cache whose size equals its retained length, so that each must allocate new suffix space. On one use the original decoding. On the other request an explicit triangle **only where the formula predicts an exposure**, including inside a later chunk of a long prompt. Continue each cache separately and trim in the original sequence. If a later prompt keeps affected states, their influence follows the corresponding branch.
- Record the maximum disagreement with the original text as counts of exact string changes after the original trimming of whitespace. Also compare the generated token count. Tabulate the differences between the two replayed paths separately from the difference to the archive. Keep every changed example and every failure. A recovered answer may still be wrong.
- Recheck the relevant outcome measures under the corrected predictions for each family. Preserve the earlier outputs. A replay of this subset measures score changes and gives no replacement for a timed service. Use masked synthetic checks and an initial replay from the first affected chain in each family to test implementation. Reuse an initial result only after the same validation as the other cases.
- No per-request outputs, token arrays or cache snapshots leave the local machine. The public record gives numerical counts by group and model settings.
