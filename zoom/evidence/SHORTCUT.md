# Can we replace a full reading with a few larger steps?

**The student learned something useful about the path. Keeping quality still cost too much.** The eight-layer model reduced 10,000-question time by 17% at a cost of four answer F1 points. Running a student and asking the full model to repair doubtful answers restored much of the quality, but it was slower than using the full model alone.

[Design](../SHORTCUTS.md) · [Initialization and training](../SHORTCUT-FIT.md) · [Repairs](../SHORTCUT-REPAIR.md) · [Shared layers](../EARLY-ROUTE.md) · [Commands](../REPRODUCE.md#am-reopening-a-window-after-a-short-reader)

## A finite step along a learned path

We kept each purchased interval fixed. A student with fewer transformer layers approximated larger steps between states of the original 12-layer network. A direct student learned the endpoints. A matched student also learned changes in hidden states. We additionally tried teaching which phrase would win across all possible rival scores. The [integral](../THEORY.md#167-integrate-every-rival-threshold-without-drawing-any-rivals) replaces a long list of synthetic competitors. A residual network can be viewed as a sequence of state updates. These tests require no assumption that the states form a conservative gradient.

The [training-side choice](../results/shortcut_six.csv) favored the six-layer model taught the intermediate changes. We transferred its recipe to four and eight layers. The [development winners](../results/shortcut_winners.csv) improved from 63.21 to 63.98, 71.32 to 72.48 and 74.37 to 75.25 F1, respectively. All missed the teacher's 82.16 by much more than the proposed 0.35-point allowance. Four epochs used a common initial layer choice at each depth and equal batch order. These experiments cover a specific training budget and student family.

## Why paying for repairs is expensive

With different weights, a failed student read cannot reuse an earlier layer of the full network. For 3,072 development questions, 3,561 candidate calls and 393,187 input tokens, we computed the cheapest possible way to buy teacher answers after buying the student. Require the exact winning paragraph and offsets. Keep a wrong nonwinning vote if it cannot matter. Sweep the possible winning scores and update only the rivals whose cheapest admissible vote changes. The [proof](../THEORY.md#185-cheapest-repair-preserving-an-exact-winning-address) allows future knowledge. No serving policy gets this information.

| Student | [Minimum full reruns](../results/shortcut_hindsight.csv) | Minimum token-layer work as % of full |
|---|---:|---:|
| Four layers | 1,414 | 76.22 |
| Six layers | 1,045 | 82.14 |
| Eight layers | 828 | 92.16 |

Even the lowest cost exceeds the 50% target before input lookup, padding and scheduling. A feasible [repair rule](../results/shortcut_pick.csv) chose four layers and reopened 3,317 of the calls. Its padded work was 127.32% of the full reader's. Stricter agreement cost 133.14%.

We then tested [sharing the teacher's own activations](../results/early_route.csv). Let an oracle choose the depth of every candidate among 4, 6, 8 and 12. Preserving the winning address still required 52.11% of the original unpadded layer work. Allowing a losing candidate to withdraw before any layer brought it down to 43.26%. Also allowing the earlier pointer to vote at no **additional** layer cost lowered the floor to 30.29%. That last case withdrew 841 votes, kept 1,324 pointer votes and reached full depth 508 times. The pointer still needs upstream computation. The [lower bound](../THEORY.md#189-when-a-verifier-can-stop-continue-or-withdraw) explains which action set could support a factor of two. It gives no method to find those votes cheaply.

## The actual service

[103 configurations](../results/shortcut_live_test_audit.csv) each handled the same 10,000 distinct requests. A fixed collection write is included for each. Shared model training and loading are separate. All short-reader rows below used the same first purchases as the full reader at the 128-token mean allowance. New verifier tokens are an additional charge.

| [Policy](../results/shortcut_live_test.csv) | Total seconds | Answer F1 | Source hit | Hard F1 |
|---|---:|---:|---:|---:|
| Eight full passages | 280.22 | 83.41 | 88.27 | 42.69 |
| Full reader on chosen intervals | 46.43 | **83.71** | **89.76** | 20.51 |
| Four layers, endpoints | 29.98 | 68.36 | 88.07 | 13.39 |
| Four layers, intermediate changes | 29.96 | 69.81 | 88.32 | 14.59 |
| Six layers, endpoints | 34.19 | 76.42 | 88.79 | 12.89 |
| Six layers, intermediate changes | 34.19 | 77.00 | 88.93 | 13.88 |
| Eight layers, endpoints | 38.03 | 79.34 | 89.04 | 18.43 |
| Eight layers, intermediate changes | 38.47 | 79.67 | 89.16 | 17.67 |
| Released ELECTRA control | 32.38 | 79.02 | 88.53 | 16.88 |
| Four layers then selected repair | 54.62 | 83.39 | 89.54 | 19.08 |
| Four layers then strict repair | 55.84 | 83.71 | 89.77 | 20.51 |

The [paired comparison](../results/shortcut_live_test_diff.csv) puts the eight-layer speed ratio at 1.21× [1.18, 1.22], with −4.04 F1 points [−4.63, −3.44] relative to the full 128-token policy. The primary repair added 119.44 teacher tokens to the first 127.99 student tokens per request. It reached 0.85× [0.84, 0.86] and −0.31 points [−0.44, −0.17]. The 140 difficult questions reveal a cost already present before shortening the reader.

**Implication.** Spend work deciding which rival could change the winner before committing to a second reader. A short student is a poor cancellation mechanism when a verification failure forces a full restart. The 7.04× ratio of another returning policy against eight full reads in this same [screen](../results/shortcut_live_test_leaders.csv) shrinks to 1.07× against the simpler 112-token control. Selecting the fastest row after the timing run adds uncertainty. The policy comparison is exploratory on repeated questions.
