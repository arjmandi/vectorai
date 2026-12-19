# Six prompt tokens changed the answer

**On the one prompt that disagreed, keeping only the shape of the six-token ending fixed was sufficient to get the original answer back.** The reader reused the first 780 positions as usual. Every saved key, value, first score and generated token now matched fresh computation. Changing three attention calculations on those last six tokens was also enough to reproduce the other answer exactly.

[Original case](STABLE.md#what-changed-the-one-remaining-answer) · [Test plan](../STABLE-TAIL.md) · [Numerical results](../results/stable_tail.csv) · [By layer](../results/stable_tail_layers.csv) · [Projection check](../results/stable_tail_projection.csv) · [Device code](../experiments/stable_tail.py)

## What was held constant?

The 1,542 input tokens are identical in both executions of Qwen3 4B. The ordinary cold run processes 512, 512, 512 and 6. The earlier reuse forced end positions 428, 780, 1,292 and 1,542. A fresh calculation with this second schedule reproduced the changed answer. All differences in stored keys and values were in the final six positions, **zero** in positions 1 through 1,536. We preserved both original generations, the 80-token cap and the same valid attention positions.

| Final prefill calculation | Key differences | Value differences | First score differences | Tokens generated |
|---|---:|---:|---:|---:|
| Original fresh execution | 0 | 0 | 0 | 42 |
| Changed cuts, last block 250 | 194,531 | 206,304 | 143,974 | 56 |
| Keep earlier cuts and add a break before the final six | 0 | 0 | 0 | 42 |
| Actually reuse 780, process 512, 244 and 6 | 0 | 0 | 0 | 42 |

All differences above are counts of numerical entries relative to fresh computation, including all 36 layers for keys and values. The previous answer and the changed answer shared seven generated tokens. These observed differences establish sensitivity to the computation. They do not determine which text was preferable.

## Where did the difference first appear?

We compared the same last positions calculated inside a 64-row block and as separate calls with 25 different ending lengths. The normalized input embeddings matched for all tested lengths. In the first layer, before any token-to-token attention, the six-row calculation already differed in 17,407 query, 4,310 key and 5,149 value projection entries. After normalization and position encoding, 4,160 key entries still differed.

The first-layer projection discrepancy was present at every length from one through nine and vanished at every tested length of ten or more. At these 16 longer lengths **the entire recorded state and answer** matched the changed 250-row execution. At lengths seven through nine some differences extend earlier than the final six because the short block now starts earlier. At lengths one, two, seven and nine, the 42 generated tokens matched the original despite different states and first scores. This is why comparing words alone would miss the problem.

The transition is consistent with the [length-dependent quantized product](https://github.com/ml-explore/mlx/blob/v0.27.1/mlx/backend/metal/quantized.cpp#L791-L834) in MLX 0.27.1 on this M1 Pro. The threshold is empirical for the model, hardware and dimensions here. Different sites in the same model can use different thresholds.

## A direct intervention

We kept the actual six-token ending. For a chosen calculation we ran 16 rows and discarded the ten extra output rows. For linear projections the inputs added were zero rows. For attention mixing the added queries could never become keys. The [code](../src/stable_switch.py) checked that the six real queries saw exactly the same allowed keys as before. It also checked the number of calls changed at every layer.

| Changed attention calculations at the six-row ending | Generated tokens | Exact numerical match |
|---|---:|---|
| None | 42 | Original |
| Input projections alone | 42 | Neither |
| Mixing alone | 42 | Neither |
| Output projection alone | 42 | Neither |
| Mixing and output | 42 | Neither |
| Input and mixing | 56 | Neither |
| Input and output | 56 | Neither |
| Input, mixing and output | 56 | Changed execution |
| Feed-forward projections alone | 42 | Original |
| All three and the feed-forward projections | 56 | Changed execution |

The input projections exposed the first discrepancy. Changing those alone did not change the answer. Switching them with either downstream operation changed the answer while leaving discrepancies in the state. Switching all three recovered the other state. That distinction turns an observation about rounding into a reproducible intervention on this case.

The [online design](STABLE-ONLINE.md) protects the final short call without knowing the future. A test of many other prompts still has to examine both numerical parity and elapsed time. The diagnostic itself measures neither a speed advantage nor a population error rate.
