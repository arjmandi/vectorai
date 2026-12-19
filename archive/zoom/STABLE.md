# Can zoom levels share an exactly reproducible computation?

[Residual case](evidence/TRIANGLE.md) · [Earlier prefix planning](src/prefix_order.py) · [Numerical audit](TRIANGLE.md)

## Why try it?

After correcting the causal mask there was one difference left in the 304 cached versus fresh answers we checked. Its question, story and input words are the same in both runs. A greedy choice can change if the same calculation is split differently. We need to distinguish variation in positions, inputs, groups of words, stored state and arithmetic before crediting a change to the information in the book.

The goal is to **keep the evaluation of a particular prompt the same whether it starts from zero or reuses work**. This question is separate from semantic accuracy. Repeatably wrong answers are still wrong.

[RadixAttention](https://arxiv.org/abs/2312.07104) shares common prompt prefixes. [Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) addresses numerical variation at the operator level. [SGLang](https://docs.sglang.io/docs/advanced_features/deterministic_inference) supports deterministic operation on selected backends. [Vosti](https://arxiv.org/abs/2609.38981) considers a stronger requirement across different schedules. Here we can specify one schedule for each path in a known collection before processing it on the local backend. We study the best schedule in a restricted class, without claiming general invariance or first use of a prefix tree.

## The rules

- The application has a list of future views available, for example four ordered word budgets. Their tokenized prompts are known before the first answer. A generated answer cannot be an input to a later view. The service owns one cache and can keep only a prefix of the immediately previous request.
- Make the same decision to end a reusable block at a given proper prompt prefix for every prompt containing that proper prefix. The decision can depend on the complete list. Blocks have a positive length at most $B$. Each reusable endpoint is a multiple of $h$, where $h$ divides $B$. Each request ends with a private block containing its last token. The remaining unused part of an old cache and generated words are discarded.
- For cold execution use this same plan without any cache hits. For reuse, keep the longest common prefix ending on a shared block boundary. Both runs feed the same blocks from the same initial conditions. A prompt appearing in two separately planned collections may have different boundaries.
- Pay $a+bj$ for processing position $j$ starting at one, plus $f$ for invoking a block. All costs are nonnegative integers. The attention charge counts only allowed keys. The primary comparison uses $(a,b)=(1,0)$. A second uses $(1,1)$ as a sensitivity check on the cost of distant positions. These are counts, without wall-clock interpretation.

## Verify the optimum first

Compare a compressed prefix-tree recurrence with exhaustive search over every legal subset of endpoints for small collections. Include nonconsecutive requests with the same prefix, terminal tokens, strict prefixes, identical prompts, unused alignment opportunities and a zero call charge. Check the bill again by reading the materialized schedule in order. Verify every synthetic schedule for $h=16$ against the exposure formula of §595 on width 128.

Then reconstruct exactly 684 four-view sessions from the archive. Use the first 228 progressive requests, and the 228 original plus 228 concise requests from the second panel. Use the tokenizer, templates, order and stored prompt sizes. For each alignment 1 and 16 test caps 128, 256 and 512 and fees of 0, 16, 64, 256 and 1,024 token units. Scale the second fee schedule by 1,024. Compare with the fixed grid of the same cap, fixed smaller uniform grids down through 16, no reuse, and unrestricted reuse up to the penultimate token. The last is a lower bound that may not be reproducible. Report tokens, attention pairs, calls, counts of sessions improved and exact objective values. Keep both panels separate.

## GPU check

Start with the unflagged discrepancy on the third view of row 45 in the first wave. Recreate both archived paths before interpreting any reason for their divergence. Compare prefill and subsequent greedy choices with and without the earlier answer generation. Diagnose the first differing decision on common inputs and the margin for the runner-up. Keep words, logits and individual token identities private.

The primary aligned policy uses $B=512,h=16,a=1,b=0,f=64$. Also use fixed blocks at 512, and the corresponding freely placed policy with explicit masking. Require bitwise identity of visible cached keys and values, the next-token scores and complete answer token IDs between the fresh and reused executions of a given schedule on the tested paths. Measure the cost of achieving that identity using the same clock boundary on the same requests. Do not equate agreement of two schedules with agreement between fresh and reused computation for one schedule. A separate GPU plan will specify the audit panel and timings before starting the comparisons.
