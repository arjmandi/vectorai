# Can a single causal pass evaluate many exact prefixes?

[Mask failure](evidence/TRIANGLE.md) · [Earlier causal experiment](ORCHID.md) · [Research criteria](GOALS-UPDATE.md)

This is a numerical method for offline measurement. It grants no free answer cache or hidden work to a service. A causal transformer can share exactly those intermediate states computed from the same complete token prefix. Each new token sees its ancestors and itself, with no sibling. Each position is the length of the path from the root minus one, including when a shorter suffix is represented later in memory than a longer one. This can evaluate many readings of an expanding passage without evaluating every prefix separately.

## Required invariants

Build a tree of token prefixes for an explicitly specified list of independent prompts. Use shared prefix nodes up to but **excluding** the final token of each request. Preserve a distinct decision node even when two complete prompts match. Use an explicit square mask of Boolean ancestor relations. Split into bounded blocks and reissue the common prefixes across blocks as needed. Verify every leaf's visible token sequence, position sequence, earlier-node dependencies, total prompt count and path length against the original. Never allow a later question to change the ancestors of an earlier one. Add tests for repeated inputs, one string prefixing another, no common prefix, nonaligned lengths, and branches whose local position differs from their row index.

Derive the equality in real arithmetic for an ordinary causal model using rotary positions and tokenwise normalization. Check a tiny causal network independently. On the actual MLX reader compare blocked and independent decisions, record absolute logit and margin errors, and reverse or perturb other branches. Rounding in weights, activation arithmetic, position rotation, masked attention and output projection can all change a tie. Inspect actual numerical results before freezing either production schedule. Keep the primary decision scores of the chosen implementation. Keep final output projection on a chosen answer vocabulary distinct from any unrestricted decoding claim.

## What to report

Count all logical prompts, their input tokens and actual physical tokens including duplicates caused by splitting. Record maximum block width, attention work, initial loading, inference time under concurrent use, peak memory and answer disagreement in the numerical checks. Compare to independent processing on the same weights and label projection. Token reductions and an arithmetic proof of conditional independence alone do not establish throughput, stable rounding or any of the three service goals.
