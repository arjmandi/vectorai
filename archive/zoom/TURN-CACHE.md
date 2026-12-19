# Can a different reading order avoid extra attention computation?

Keep *exactly* the same paragraph sets at each user-selected level of [the reading test](TURN.md). The aim is to eliminate repeated computation on those sets while respecting their boundaries. Never credit a word newly included in a prompt with extra evidence simply because it has a new order.

## Starting point in the literature

[RadixAttention](https://arxiv.org/abs/2312.07104) exploits common token prefixes. [Prefix Sharing Is a Sorting Problem](https://arxiv.org/abs/2609.13692) expresses free reordering as a hierarchy of request sets and gives algorithms and approximation results. [KaleidoKV](https://arxiv.org/abs/2611.19253) jointly considers evidence order and scheduling in batches. Those results motivate a specific constrained problem. Each user may keep asking for greater detail, the next display must include every earlier paragraph, and the order of the users can be fixed. Earlier paragraphs cannot move when a new one appears. A reader who accepts arbitrary changes to display order is a separate control.

## Questions to test

- If each question imposes its own order constraints on the evidence, what is the most that a group can share at the start? Analyze the case where two users require incompatible orders on the same evidence.
- With only the preceding prompt's states retained and all levels of one request contiguous in the arrival order, find the least possible total number of paragraph tokens processed. The next question must start at its shortest view. The previous question ends at its longest. Try a dynamic program over contiguous groups and check against exhaustive search.
- Also allow groups to branch and finish later. Compare a free-order bound, a greedy hierarchy and the exact optimum where possible. Measure how much sharing is attributable to a repeated **question at different levels**, versus **distinct questions** about the same book. Check how much extra would be possible if the reader surrendered the ordering constraints.
- Bill each paragraph as a marked block in the Qwen tokenizer, including its position. Verify the effect of measuring actual token prefixes separately. Account for planning and the number of input positions separately. This planning study cannot establish elapsed GPU savings. Use the paired clocks and language measurements in TURN for those claims.

Use the complete 1,953-question arrival stream, the released 32M, selected 96 and quarter policies, the large 400M reader, and the prior without reviews. Separate a fixed arrival block of at most 32 from the full title. Make no changes to the chosen paragraphs or selected policies in response to the size of the gain. Run on an earlier cached proposal set first to check viability. Exclude supervision from scheduling and diagnostics of computation.
