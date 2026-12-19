# Can early answers resume without giving up the guarantee?

**Yes. That helped more on long streams.** Across 30,291 questions the new rule needed **7.523 reads** on average, down from 7.841. On the primary panel of 5,527 it needed **7.702 instead of 7.525**. A simpler check with a constant multiplier used 7.456 on the large panel and 7.820 on the small panel. No rule came close to halving the work.

[Plan](../RESUME.md) · [Proof and prices](../THEORY.md#607-resume-early-decisions-as-verified-cases-accumulate) · [Original limits](SHIELD.md) · [Expected costs](../results/resume_stream.csv) · [One replay](../results/resume_draw.csv) · [Certified rates](../results/resume_rates.csv) · [Training choices](../results/resume_floors.csv)

## How restarting works

The hidden group consists of questions whose best passage appears after the fourth inspection. A short answer can miss the winner without ever finding out that the question was in this group. Keep two promises per stream with joint confidence at least 95%. The final discrepancy rate across all questions should be at most 1%. At every prefix at most 5% of the late group so far should receive a different address from exhaustive reading.

We use only late members whose full answers have already been computed. On every offer we require a random check with a probability that falls as this count grows. The service can pause early answers when the group check catches mistakes. More verified cases allow it to resume.

| Verified late members | Group discoveries still allowing an offer | Required group check |
|---:|---:|---:|
| 0 | 0 | 99.27% |
| 19 | 1 | 95.05% |
| 57 | 2 | 85.62% |
| 190 | 5 | 67.51% |
| 380 | 10 | 57.65% |
| 608 | 16 | 52.50% |

An additional check for all questions can require a higher probability or close all early answers permanently. Both checks use one uniform draw. The guarantee follows by bounding a product that grows on an unseen error and shrinks on a detected one. Only the proof needs access to unseen errors. The service chooses each action from the past, then receives the new outcome. A published seed is useful for repeating these fixed observations. It would be inappropriate for an adversary choosing questions in response to future coins.

## Where the savings came from

Expected costs weight questions equally. **Earlier** stops permanently after the second detected group mistake. **Restart** is the new rule. **Constant** changes its multiplier and threshold as described in [§608](../THEORY.md#608-rational-rates-and-the-cost-of-a-new-discovery). **Reopened** counts transitions from a required completion to renewed eligibility, even if the next question will get a full answer. **Late errors** use the group's own denominator for the restart rule.

| Stream | Earlier | Restart | Constant | Reopened | Late errors |
|---|---:|---:|---:|---:|---:|
| DROP | 7.19 | 7.49 | 7.63 | 0.00 | 0.54% |
| DuoRC | 7.27 | 7.52 | 7.65 | 0.00 | 0.52% |
| RACE | 7.57 | 7.74 | 8.00 | 0.00 | 0% |
| RelationExtraction | 7.89 | 7.94 | 8.00 | 1.00 | 0.18% |
| **First four** | **7.525** | **7.702** | **7.820** | **1.00** | **0.42%** |
| TriviaQA-web | 7.97 | 7.26 | 7.30 | 6.05 | 0.99% |
| SearchQA | 7.88 | 7.58 | 7.41 | 12.22 | 1.49% |
| **All six** | **7.841** | **7.523** | **7.456** | **19.28** | **1.02%** |
| SQuAD control | 7.93 | 7.71 | 7.43 | 5.98 | 0.78% |
| AdversarialQA control | 7.36 | 7.24 | 7.42 | 0.08 | 0.73% |

On the six sets, the new rule saved 6.29% of reader tokens. Expected discrepancy was 0.086% overall and 1.024% in the late group, up from 0.016% and 0.230%. Answer F1 was 47.01 for the new, earlier and exhaustive readers to two decimals. The new reader scored 21.03 on late cases against 20.88 for exhaustive reading. The shared draw delivered 31 discrepancies of which 19 were late, within every relevant allowance. All 120 method and stream pairs stayed within their limits on that draw. The guarantees apply separately.

## Check the offers as well as the audit

On the three development collections, 795 of 9,861 questions had a late winner. We learned three minimum confidence cutoffs by allowing incorrect offers on at most 7, 19 or 39 of these 795. The cutoffs restrict the actions proposed by the [existing value equation](SENTRY.md).

| Training restriction | Earlier, first four | Restart, first four | Earlier, all six | Restart, all six | Late discrepancy with restart, all six |
|---|---:|---:|---:|---:|---:|
| None | 7.525 | 7.702 | 7.841 | 7.523 | 1.024% |
| 1% | 7.502 | 7.700 | 7.505 | 7.503 | 0.258% |
| 2.5% | 7.484 | 7.690 | 7.493 | 7.421 | 0.373% |
| 5% | 7.503 | 7.708 | 7.825 | 7.340 | 0.896% |

Rejecting an uncertain offer today can save many checks later. With the 2.5% training restriction the time spent in a group pause fell from 12,189 to 1,970 requests in expectation. With the 5% restriction the new rule saved 8.89% of reader tokens. Neither result closes the gap to the goal. Trying other discovery charges of one, four or eight with the primary base and no restrictions used 7.529, 7.603 and 7.734 reads on all six. Using bases of 9/8, 3/2 or 2 with charge two used 7.617, 7.507 and 7.584.

These are costs of replaying the same fixed observations. The weighted average across the six sets is strongly affected by the two largest collections. The best entry in a column is a retrospective comparison on familiar questions. The guarantees concern agreement under fresh private checks. They do not prove a wall-clock gain or that a human would prefer the chosen answer.
