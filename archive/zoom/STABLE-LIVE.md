# Can we explain the last different reply?

[Design](STABLE.md) · [Earlier check](evidence/TRIANGLE.md) · [Argument](THEORY.md#618-when-can-a-cached-calculation-exactly-reproduce-a-fresh-one)

## A specific observation to reproduce

In the first wave `test1`, zero-based row 45, use the same original Qwen3 4B model, template, tokenizer, greedy rule and 80-token cap. Check the first three progressive and cold prompts against the recorded text and token lengths. They must be token-for-token identical as **inputs** at each level. The third request has 1,542 input tokens and normally keeps 780 of them. There is no predicted exposure to later positions in either history.

Recreate the earlier reader and show whether it reproduces the archived outputs. Compare the first differing token under the shared generation prefix. Record how many choices agree before this step and the winning margins between the top two log probabilities. Compare final prompt keys and values by layer, before any differing generated word, and next-token scores. A changed margin under the same words could be due to an earlier hidden-state difference. Test the following interventions on the original third prompt.

1. Repeat the fresh and reused requests without keeping any generated answers between views. Construct each preceding prompt's cache by processing the same blocks as the usual request, excluding all greedy calls. Verify equality with its original branch.
2. Keep the original grouping of every complete cold block and permit sharing only at those boundaries. Use a standard trimmed cache first and a separate compact copy of the trimmed state second. Check equality with a fresh request following that same schedule.
3. On the full third prompt, use the boundary forced by the first reuse at 428, then by the next at 780, without computing any other question. Compare with the original reuse and cold branches. Explicitly supply the visibility mask on each cached multi-position call in a separate control.
4. Force a fresh calculation to use each of the new planned schedules and compare it with a reuse on the same schedule. Report score or state mismatches even if they leave the generated words unchanged. If a disagreement survives a change of schedule, rule out simple data or implementation faults before interpreting it.

## A small independent timing and repeatability check

Use two sessions without replacement per wave and role in the six input files. Draw uniformly in original row order, seed 325609 and a single Python random number generator with tasks in file order as in `stable_charge.TASKS` and roles in `stable_charge.ROLES` order. This gives six sessions per panel, 18 altogether, each with four levels. Exclude the deliberately chosen residual session from the draw. Keep the selection unchanged if a different diagnostic case shows up. Do not select by generated length or accuracy.

Each session runs in its own randomized order of four new methods, using seed 325610 for the order across the whole test.

- **Existing reuse.** Use the longest possible prompt prefix with corrected masking from the numerical audit. A cold calculation may have different boundaries. This is the speed comparison.
- **Uniform.** Keep complete 512-token blocks. Leave the last block private.
- **Planned.** Optimize canonical end positions at multiples of 16 with a 512-token cap, token price one and block fee 64.
- **Flexible.** Permit a cut after any word piece with the same prices. Supply the explicit allowed-position mask whenever a call appends several words to a nonempty prefix.

For each method run all four requests fresh and all four with reuse, alternating which runs first across methods and sessions. The experiment is pretokenized and single-stream. Charge the partition planner and cache management including all required masking, prompt processing and generation. Synchronize before taking the time. Record time to first sample separately from full generation. Hold in-process model loading and tokenizer work outside. Pay for every actual answer token generated. Compare exact prompt states and first scores after timing each request. Preserve the cached state used for answers, excluding any generated positions from the state comparison. Accuracy diagnostics and device comparisons are outside the timer. Measure all-key and all-value equality on the valid prompt prefix. Check every answer token including a terminal stop token against its paired fresh run with the same plan. Also report differences from the existing corrected fresh request.

The primary reproducibility criterion is zero differences in prompt states, first scores and generated tokens for the **planned** policy relative to its own fresh runs. A speed gain requires less total time than uniform reuse on these sessions. Include the given existing reuse in every speed comparison. Report tokens saved separately from seconds. Preserve any unexpected disagreement and diagnose it. A speed estimate on this small, familiar panel does not establish a general advantage. Even perfect equality provides no guarantee about which story details an answer captures.
