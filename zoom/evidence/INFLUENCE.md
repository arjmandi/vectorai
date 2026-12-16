# Paying for a second opinion helped. Passing it along did not.

**The strongest local correction reached 41.72% complete evidence. Propagating the replies on a word graph reached 40.88% at the same 64 checks.** The 96-check contextual reference remained ahead at 43.17%. The propagation model reduced a probability error on the test books, yet failed the planned display comparison.

[Question](../INFLUENCE.md) · [Choices](../INFLUENCE-FIT.md) · [Mechanism §§446–448](../THEORY.md#446-how-far-can-a-paid-signal-travel) · [Source credits](../INFLUENCE-SOURCES.md) · [Measurements](../results/influence_test_outcomes.csv)

## How we tested it

Start with the unreviewed [small encoder](ROLES.md) and 512 independently selected addresses per question. Ask the same [adapted 32M model](../RACE-REVIEW.md) to judge each question alongside one paragraph. Collect a maximum of 96 replies in first-stage score order. Restrict each comparison to its paid prefix. Use the same physical observations across controls to isolate the effect of the predictions. Real-time costs at another prefix still require a new clock.

For a new question, choose up to 48 prominent words, using the text of that question and book. Connect passages through their shared words. The field begins at zero and is driven by the replies, including which parts of the question a passage seems to address. At equilibrium each reply has contributed along paths of all lengths. We explicitly subtract every contribution that comes back to the originating address, so that a paragraph's locally available reply cannot reappear in its own graph features. A simpler model uses only one step, and another rotates the replies across senders in these extra features only.

The [narrow computation](../src/influence.py) solves at most 48 simultaneous equations per channel. A full reference solves 512. Across 40 [development](../results/influence_val_features.csv) and 100 [test checks](../results/influence_decisions.csv), the maximum absolute difference was below $5.7\times10^{-15}$. Of the 999,936 test address proposals, 69,362 had no link to one of the chosen terms. Such an address has no incoming graph signal.

On the first 96 proposals, the GPU actually evaluated **71,904 development and 187,488 test pairs**. For 152,821 test pairs a previous CPU score was also available. Token counts agreed and the largest score difference was 0.02898. Independent tokenization of 1,020 test pairs reproduced every token. Test inputs consumed 36,151,833 model tokens, or 37,095,424 with padding. The [ledger](../results/influence_test_read.csv) covers this acquisition under concurrent workloads. It does not time the live end-to-end service.

## Holding the number of calls fixed

The 1,024-word display charges complete paragraphs. The following percentages weight each of the 19 eligible titles equally. Counts weight the 1,861 gradeable requests equally. On the right each method has access to the same 250 feasible completions out of 480 four-source requests, except that the contextual comparison has its own candidates.

| Rule | Checks | Complete | Coverage | Count | Four-source count |
|---|---:|---:|---:|---:|---:|
| Unreviewed, plain | 0 | 37.67% | 62.06% | 679 | 11 |
| Update only reviewed paragraphs | 64 | 41.12% | 65.83% | 742 | 12 |
| **Local update of all paragraphs** | **64** | **41.72%** | **66.25%** | **751** | **11** |
| Single step through shared words | 64 | 41.39% | 66.25% | 747 | 11 |
| **All path lengths** | **64** | **40.88%** | **65.78%** | **739** | **11** |
| Rotate senders in graph features | 64 | 41.33% | 66.13% | 745 | 12 |
| All path lengths | 96 | 41.37% | 66.38% | 749 | 13 |

On development titles, each method scored highest at 96 and the field's cheapest depth within 0.01 reward of its best was 64. The main 64 check comparison was fixed in advance. The field trailed the local model by 0.84 percentage points [−2.54, +0.33 for the signed change] and the direct one-step model by 0.50 [−1.82, +0.85]. No preselected advantage in completion or coverage over either cleared zero. The same remains true for the 480 four-source questions. The intervals use 20,000 paired title resamples with adjustment for 20 comparisons. These familiar test titles provide exploratory evidence.

Against the [static 64 check service](SWIFT.md) the change was +0.80 [−0.51, +2.05] points in completion and +0.47 [−0.56, +1.59] in coverage. Against its stronger contextual 96 check reference the changes were −2.28 [−3.81, −0.48] and −2.18 [−3.44, −0.76]. Both point losses exceed the allowed one point. No speed result can turn this combination into a pass.

[Validation menu](../results/influence_menu.csv) · [Selected settings](../results/influence_selected.csv) · [Work-level results](../results/influence_test_work.csv) · [Paired uncertainty](../results/influence_test_paired.csv)

## Why the answer is still missing

On the four-source requests, giving the graph 64 checks [recovered five and lost five](../results/influence_test_changes.csv) compared with unreviewed plain sorting. Both methods recovered six in common. Both failed on the other 234 feasible cases. A different first study, using the dynamic role rule without further reviews, found 12 in total. The new comparison's starting point is the simpler plain rule that found 11.

On the 1,858 uniquely located requests, the sum of independent per-address log losses averaged 7.028 for the field, 7.064 for local and 7.066 for one step. The corresponding summed squared errors were 1.328, 1.340 and 1.342. These [diagnostics](../results/influence_test_forecasts.csv) are distinct from the earlier conditional set likelihood. About 0.3845 of the 2.233 marked addresses per request in the initial proposals were still uninspected after 64 checks. Only 0.046 percentage points of total coverage came from the field's unreviewed candidates. It could promote those candidates but almost never did. The [next test](../SCATTER.md) opens the remainder of the ledger.

For the field at 64 checks, a nested display covers 49.25%, 55.77%, 64.36% and 67.99% of marked sources at 256, 512, 1,024 and 1,536 words. Complete evidence rises from 28.12% to 32.88%, 39.84% and 44.11%. An independent 1,024-word display recovers 40.88%. That separate display scores 40.66% on all 1,919 mapped questions and 40.20% including unlocated sources over all 1,953. These are source retrieval outcomes. They do not measure free-form answer quality.
