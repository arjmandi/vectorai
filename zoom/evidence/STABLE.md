# Can we save most of a reusable prompt without changing its computation?

**In the accounting model, yes.** Choosing common boundaries for each group of four views reduced the number of prompt positions processed by 30.29% compared with a fixed 512-token grid. It processed 0.95% more positions than a scheme allowed to split anywhere without preserving the computation. It needed **48.34% more block calls** than that unrestricted lower bound. Time and answer identity are separate tests.

[Model](../STABLE.md) · [Proof and limits](../THEORY.md#618-when-can-a-cached-calculation-exactly-reproduce-a-fresh-one) · [Costs](../results/stable_costs.csv) · [All fixed grids](../results/stable_uniform.csv) · [GPU protocol](../STABLE-LIVE.md)

## Why these boundaries matter

A reader can answer one question at several depths by appending evidence before a common closing instruction. The token sequence grows. The story is the same. In a finite-precision model, processing a shared paragraph as a new block on one occasion and as part of a larger block on another can give different states. A safe way to share the computation under the assumptions of §618 is to end the reusable blocks at exactly the same positions, even for requests starting with an empty cache.

Consider three eight-token prompts with seven common words, a block limit of eight, and a call fee equivalent to two positions. A fixed grid uses one call on each prompt. The total price is 24 positions plus six for the calls. One reusable block of seven followed by three private last words costs ten positions plus eight for four calls. The planner makes that choice before seeing any answer.

## Prompt work on the two panels

We used the original token IDs reconstructed from the prompts and checked every length and shared prefix against the archive. The first 228 question sessions use a progressive view. On a second panel of 228 questions we measured both original and concise requests. These are **684 sessions for 456 questions on the same 19 books**. Each session has four requests with growing word budgets. The orders of the words, questions and views are fixed.

The main calculation charges one per prompt token and 64 per call with a maximum of 512 prompt tokens per block. The plan can end a reusable block at any multiple of sixteen. A private block always includes the last token. The free boundary column relaxes these conditions and retains as many previous positions as possible. It gives a lower bound. The best grid is chosen by cost at the same fee.

| Sessions | Fresh tokens | Fixed 512 | Best grid per session | Planned | Free boundary |
|---|---:|---:|---:|---:|---:|
| First, progressive | 1,143,003 | 769,243 | 628,699 | 535,979 | 530,956 |
| Second, original | 1,143,057 | 770,321 | 630,289 | 537,041 | 532,082 |
| Second, concise | 1,152,177 | 773,809 | 632,497 | 539,617 | 534,362 |
| **Total** | **3,438,237** | **2,313,373** | **1,891,485** | **1,612,637** | **1,597,400** |

On every one of the 684 sessions the chosen plan cost less than the best among six uniform grids even when that baseline could select its width separately for the session. Over all sessions its token-plus-call bill was 2,006,621 versus 2,447,453 for that control and 1,863,000 for the unrestricted lower bound. Using the best single width in each panel cost 2,447,581. The selected single width was 256 in all three. It processed 628,443, 630,289 and 632,241 positions respectively. The per-session control sometimes paid for slightly more tokens to avoid additional calls. No reserve of generated words contributed to savings.

| Computation | Calls | Tokens | Permitted attention pairs |
|---|---:|---:|---:|
| Cold using the same plan | 10,944 | 3,438,237 | 2,780,381,805 |
| Fixed 512 | 5,624 | 2,313,373 | 2,238,098,797 |
| Best grid for each session | 8,687 | 1,891,485 | 1,986,098,541 |
| Planned, aligned | 6,156 | 1,612,637 | 1,770,151,373 |
| Planned, flexible | 6,156 | 1,597,414 | 1,756,519,817 |
| Unrestricted lower bound | 4,150 | 1,597,400 | 1,756,512,605 |

Making every position eligible for a cut, while retaining common boundaries, placed the plan just 14 processed tokens above the lower bound. Those flexible calls would expose 12,764 query positions under the particular broken implicit mask of §595. The aligned schedule exposes zero under that formula. Use the explicit rule for the flexible method. When the objective counts one per token and one per permitted attention pair with a fee of 65,536, the aligned schedule saved 14.38% of cost against a separately tuned grid for each session.

The solver matched exhaustive search in 270 small, varied tests. Each materialized plan has its bill checked by independent replay. The model omits tokenization, kernel dispatch details beyond a fixed fee, padded arithmetic, generation, cache maintenance and concurrency. The fee is illustrative. Finding the exact minimum under this model is not a measurement of service latency.

## What changed the one remaining answer?

**Changing the block boundaries alone reproduced it.** We checked the one remaining discrepancy from 304 earlier comparisons in the first panel. On the third view the two paths had exactly the same 1,542 input tokens. Reading them afresh at the usual block boundaries produced 42 generated choices. Keeping 780 prompt positions from earlier views produced 56. Both matched their original archives. The first seven decisions matched each other. On the eighth, the full and cached paths each favored a different token by a log-probability gap of 0.5. Neither was a tie.

[Plan](../STABLE-LIVE.md) · [Dispatch correction](../STABLE-CASE-REPAIR.md) · [Interventions](../results/stable_case.csv) · [Layer counts](../results/stable_case_layers.csv) · [Mask tests](../results/stable_case_shapes.csv)

| Test on the third prompt | Reuse | Prompt blocks ending at | Generated | Match |
|---|---:|---|---:|---|
| Original fresh | 0 | 512, 1,024, 1,536, 1,542 | 42 | Fresh |
| Original reuse | 780 | 1,292, 1,542 | 56 | Reused |
| Force the reused cuts, even with no cache | 0 | 428, 780, 1,292, 1,542 | 56 | Reused |
| Same forced cuts and explicit visibility | 0 | 428, 780, 1,292, 1,542 | 56 | Reused |
| Reuse only full 512-token blocks | 512 | 1,024, 1,536, 1,542 | 42 | Fresh |
| Plan shared cuts on a grid of 16 | 768 | 1,280, 1,488, 1,542 | 56 | Same plan, fresh |
| Plan freely with explicit visibility | 780 | 1,292, 1,499, 1,542 | 56 | Same plan, fresh |

The match compares every valid prompt key and value, the full score vector for the first generated token, every generated token and the text. Reconstructing earlier prompts without generating their answers, making a compact copy after trimming, and forcing the explicit mask all left the reused result unchanged. No later-word leakage appeared on any of the 22 tested input shapes. We corrected an [outer dispatch error](../STABLE-CASE-REPAIR.md) before the complete replay and kept the original roster.

Between fresh and reused paths, 194,531 prompt key coordinates and 206,304 prompt value coordinates differed across the 36 layers. Layer one already had 4,160 and 5,149 changed entries respectively. At the end of the prompt 143,974 next-token scores differed, though both paths still made the same first greedy selection.

Matching each plan's own fresh computation worked for all three alternative policies in this case. Both new planned layouts also gave 56 choices, with the same first disagreement against the original fresh answer. That does not establish that either answer was better. A further diagnostic can change one cut at a time to see whether the short final block explains the arithmetic difference.
