# Can we reuse a larger reader's history safely?

[Question contract](DAISY.md) · [Path gathering](PETAL-LAYOUT.md) · [Ownership](PETAL-OWNER.md)

On training only, use eight successive independent inputs at the start, one-third and two-thirds points in the sorted prompt list and the eight around the longest sequence. Keep all 32. Compare the three final logits and every intermediate readout against individual execution. Include ordinary padding, a square ancestry mask, gathering the full causal histories for attention only, terminal query ownership, and a reversal of prompt order. Use caps of 512 and 768 projected positions and at most 2,048 expanded positions for gathered attention. Check isolation from unrelated token changes. Count all positions in every schedule.

Keep only a schedule with no altered decisions, prioritizing no logit drift at all. If none succeeds, refine implementation or use individual execution. Hold the scheduling decision and resulting scores apart from the answer annotations. This is a feasibility study on the current GPU. Timing under concurrent use cannot count as a service claim.
