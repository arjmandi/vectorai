# Can a small field recover a fine distribution over answer positions?

**Yes, under a specific condition.** In 7,830 original Natural Questions validation requests, 247,106,150 possible source answers collapsed to 1,635,944 groups for one optimization. That is a factor of **151.05 in the number of latent variables**. At a log residual of $10^{-4}$ the leading source state matched a much finer solution on all 7,830 requests. That finding compares two numerical solutions of the same model. It says nothing yet about whether either picked the human answer.

[Question](../TARRAGON.md) · [Frozen space](../TARRAGON-SPACE.md) · [Numerical test](../TARRAGON-RESOLUTION.md) · [Proof](../THEORY.md#969-exact-coarsening-of-a-field-over-source-intervals)

## What is being compressed?

For a fixed question the neural reader assigns start and end scores to the actual words in each of up to 16 selected inputs. Keep each distinct legal span of at most 30 WordPieces and the specific proposed multi-run answers. If three crops all propose the same coordinates, that is one possible state. Across all requests, 257,424,079 occurrences became 247,106,150 states. The largest single question had 85,872 possible states. These figures are accumulated across different questions, not one simultaneous field over an entire library.

Measurements ask whether a state is an exact proposal, fits within particular proposed words or fits within a neural crop. **Two states with the same yes/no answers to every measurement share a single correction factor.** Their original relative weights do not change. Store the sum of their starting weights for the solve, then multiply the group result by each original share. This is exact for the specified objective. A finer question that distinguishes the states would require a finer grouping.

There were 31,559 states and 209 groups per request on average. One group could include 6,870 states. Twenty measurement rows had no compatible state and contributed only a fixed cost. The [code](../src/tarragon.py) preserved those requests. After expanding the principal solution and summing again in reverse order, the largest discrepancy of any measurement was $8.33\times10^{-16}$.

## How far does one need to solve?

Use the original article reader at unit inverse temperature. Use equal reliability of the three measurement families with duplicate crops sharing a unit weight. Compare each stopping rule to the same $10^{-10}$ reference. A sweep updates each supported measurement once. The last column bounds the change in probability for **any** covered set, under the model. It is the largest such bound over the full panel, not an observed human error.

| Stop | Mean sweeps | Max sweeps | Changed leading state | Mean relative L1 | Maximum probability bound |
|---|---:|---:|---:|---:|---:|
| One sweep | 1 | 1 | 1,724 | 0.2354 | 0.6476 |
| $10^{-2}$ | 12.83 | 41 | 6 | 0.000671 | 0.00523 |
| $10^{-4}$ | 25.64 | 80 | 0 | 0.00000505 | 0.0000542 |
| $10^{-7}$ | 45.18 | 136 | 0 | $4.15\times10^{-9}$ | $8.19\times10^{-8}$ |
| $10^{-10}$ | 64.79 | 191 | 0 | 0 | 0 |

Relative L1 is the sum of absolute changes in the fine intensities divided by their reference total on the same request, zero on empty support. The maximum measured gap between primal and dual objectives at the principal stop was $2.70\times10^{-14}$. On 50 small random systems, independent bounded optimization in the uncompressed coordinates matched the compressed objective to $10^{-9}$. The [tests](../tests/test_tarragon.py) also enumerate the legal source states, check every membership against direct containment and verify the first sweep independently. Repeating the release calculation reproduced the hashes.

## What this leaves open

The search still constructs the fine space. It needs source coordinates, local probabilities, the neural observations and enough information to undo grouping. A small dual system already has one coordinate per measurement. Its best direct implementation can exploit the same structure. The 151.05 factor is **neither a memory ratio nor a measured speedup**. It cannot be used to claim cheaper repeated inference or twofold fewer reads. A stronger measurement of utility compares actual human evidence after [fixed-budget placement](../TARRAGON-PLACE.md), with equally informed alternatives.

[Selection counts](../results/tarragon_original_val_resolution.csv) · [Full numerical results](../results/tarragon_original_eval_resolution.csv) · [Per-request numerical digest](../results/tarragon_original_eval_hash.csv) · [Native implementation](../native/tarragon.cpp)
