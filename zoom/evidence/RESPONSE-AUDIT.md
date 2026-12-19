# Can the original generated field recover a passage in a longer book?

[Decision review](../../REVIEW.md) · [Transfer plan](../RESPONSE-AUDIT.md) · [Address plan](../RESPONSE-WRITE.md) · [Grading plan](../RESPONSE-GRADE.md) · [Original search](../../bookfield/src/response.py) · [Two-book audit](../../bookfield/ATTRIBUTION-RESULTS.md)

**At best, 7 hits in 406 questions.** A simple mean of hidden states in the same four-bit address format produced **231**. Even an oracle that could pick any one of the 184 compact response rankings separately for each question succeeded only **14** times. We should retire this particular passage reader as a route to semantic zoom.

This comparison returns to the original idea. Keep the question and stored record fixed, have the second model draw the field, solve it, and see whether the returned response identifies the evidence. The reader knows which of the four books to use. It still has to locate the relevant paragraphs. All 406 questions have an aligned source. These are familiar evaluation titles, so this is a transfer of an earlier procedure to larger books, not independent evidence about new data.

## How the information travels

1. **Write a small attention record.** Reuse the four existing 256-entry writers from [RAYS](RAYS.md), one record at a time. Two used derivative targets. Two used only observed attention values. At each of the 537,196 source positions query the chosen record with the incoming MiniLM query projection. Average its responses inside each paragraph and encode that address in four bits per coordinate.
2. **Ask a new question.** A separate process sees only the frozen request projections, coefficients, addresses, length prices and numerical tables. The [reader](../experiments/response_read.py) checks file opens under the project cache, book study and result directory. It cannot consult the source text, original source matrices or answer labels for a decision. A second process holding the answer key grades only after rankings and placements are frozen.
3. **Change one step.** For each score gap the original second model generates coefficients for a velocity curve using four diffusion steps. An RK4 solver integrates sampled velocities. The resulting probabilities recover a vector per question token. The mean is compared by cosine with the book's addresses. The field table can be shared across books. It never contains the words. The numerical control uses the true velocity. Direct evaluation uses stable exponentials of the same logits.
4. **Separate writing from reading.** For each writer, use both a 33-node generated address and a directly computed address. Keep each one fixed for 23 question readers, covering direct evaluation and the two types of velocity at eleven grid sizes from 2 to 65,537. This gives $4\times2\times23=184$ alternatives. Also record 32 higher-precision or centered response controls. Give three simpler representations the identical four-bit address format, plus their unrounded and centered controls.

## What reached the top three?

| Computation on 406 questions | Any marked paragraph at 3 | All at 8 | All at 32 | Mean words in first 3 |
|---|---:|---:|---:|---:|
| Two-strength direct fit, direct address and direct read | 7 | 1 | 7 | 124 |
| Same coefficients, 33-node address and direct read | 6 | 1 | 7 | 126 |
| Same 33-node address and generated 33-node read | 7 | 1 | 8 | 125 |
| Incoming query projection, four-bit mean | 10 | 0 | 2 | 77 |
| Value projection, four-bit mean | 156 | 51 | 102 | 319 |
| **Hidden state, four-bit mean** | **231** | **77** | **136** | **289** |
| Hidden state, unrounded | 232 | 81 | 137 | 287 |
| BM25 | 285 | 104 | 148 | 243 |
| Existing finite-strength value comparison | 322 | 140 | 182 | 289 |
| Existing late interaction | 352 | 145 | 191 | 398 |
| Existing trained reranker | 368 | 163 | 203 | 385 |

[Full scores](../results/response_ranked.csv) contain totals for all methods, with words and fractional coverage summed before division. [Rechecks](../results/response_audit.csv) reproduce the earlier controls on each title, the hard subset and the pooled panel. Matching the number of paragraphs permits different amounts of text. The next comparison fixes the words.

**A one-hit improvement is real but fragile.** For that specific two-strength fit and the same generated address, switching from direct reading to the 33-node field changed 23 top-three sets. One new query succeeded. None lost a hit. The gain was +0.25 points [0.00, 0.74]. Computing both stages directly got seven as well. Across the four writers, the generated 33-node version changed 124 sets in 1,624 writer-question comparisons, with only this one extra hit. Changing from 33 to 65,537 generated nodes changed 51 sets, adding and losing **zero** hits. [Controlled changes](../results/response_changes.csv)

Reselecting the best of 184 compact rankings against the best simpler packed control in every paired sample gave **−55.17 points [−59.61, −50.00]** at three. Resampling whole titles gave [−57.88, −51.00]. The best unrounded response reached just 12. Among the 105 four-source questions the best packed response found any evidence at three only once. The hidden mean found it 63 times. Neither recovered all four at eight. The existing trained reader got 99 and 3. [Recomputed best alternatives](../results/response_groups.csv)

## Would better adaptive computation help here?

Even after seeing all the correct answers, a policy choosing any one of the 184 rankings for each individual request could recover at most **14** successes at three. Nine of these overlapped with the hidden-state reader, which found another 222 that all 184 missed. Five were unique to the response menu. Including all 32 higher-precision and centered variants increased the attainable total to 20. The [proof](../THEORY.md#1056-the-maximum-a-choice-among-saved-readers-can-achieve) counts the union of successes. Every mixture or budget restriction is bounded by the same number. It does not cover combining passages into a new ranking. [All oracle counts](../results/response_oracle.csv)

## What about the actual word budgets?

Give each method the same nested whole-paragraph placement. Count an exact hit only when **every** required paragraph is present. We report the best single method at each allowance and a separate, unattainably generous choice per request. The direct archive includes 322 alternatives from [NOVEL-CONTROLS](NOVEL-CONTROLS.md) restricted to these four titles, some with extra paid reviews. This compares the allowable output size. The four-bit hidden mean is a simpler direct control without extra reviews.

| Complete evidence out of 406 | 48 | 112 | 224 | 4,096 |
|---|---:|---:|---:|---:|
| Possible if locations are given | 24 | 81 | 176 | 406 |
| Best single 33-node generated reader | 0 | 0 | 0 | 24 |
| Best of all 184 packed responses | 0 | 0 | 1 | 24 |
| Allow a different packed response per request, given the key | 0 | 0 | 3 | 33 |
| Hidden mean in the same four-bit format | 13 | 26 | 47 | 150 |
| Best single archived direct policy at each allowance | 23 | 48 | 92 | 235 |

Against the best archived direct method the deficits were −5.67, −11.82 and −22.41 points. The respective simultaneous 95% upper limits were −3.20, −8.62 and −17.73. The average deficit was −13.22 [−16.01, −10.67]. This uses the best **fixed policy on the across-level mean** for each group. The 4,096-word result belongs to a separate schedule. These are exact paragraph hits, distinct from measuring an overview, ordinary answers or preservation of negation. [All seven word budgets](../results/response_budgets.csv)

## What did resolution and storage change?

Across all four writers, the relative discrepancy from direct evaluation on the same question inputs fell from 83.63% at two generated nodes to **0.602%** at 33 and **0.584%** at 65,537. The known velocity gave 0.0785% and 0.000056% at the latter two sizes. No score gap for any source or question exceeded the table's cap of 32. The 23 [calibration comparisons](../results/response_table_check.csv) reproduced all probabilities, preserved the mean output and scores, and matched every packed byte. [Per-method discrepancies](../results/response_numerics.csv)

For one writer across all four titles the coefficients use 1,597,440 bytes. At 192 bytes per paragraph the 9,058 addresses use **1,739,136 more**. The word prices add 36,232. Thus one logical configuration costs 3,372,808 bytes before shared components and the source archive. A single hidden-state control needs only the addresses and prices, 1,775,368 bytes. A binary32 passage address takes eight times as much as its four-bit form. Shared assets include 589,824 bytes for the dense signed transform in both packed methods, 41,706 for the diffusion weights and 65,544 per stored velocity solution table. A deployment can discard a generator after making its table. The original book and query encoder are separate. [Files and hashes](../results/response_files.csv)

The [writers](../results/response_write.csv) changed 52,076 of 6,956,544 address bytes when switching to generation. These small changes touched 27,146 of 36,232 writer-paragraph pairs. Two independent executions reproduced every address, ranking and placement. Calculating the shared tables took 1.11 seconds. The first joint [write](../results/response_write_time_export.csv) took 127.27 seconds including checks and storage, and the [read](../results/response_read_time_export.csv) 64.64 including the many alternative displays. Replays took 120.64 and 63.91. Both used previously computed projections and fits under concurrent load. These numbers represent the full audit of alternatives, with shared work. They are unsuitable for pricing a single service or claiming a speedup.

The 20,000 paired within-book question draws and 10,000 title draws preserve all competing decisions together and reselect the best policies. With only four books both remain exploratory. The [uncompressed reference](../RESPONSE-FULL.md) is a separate attribution question. We cannot infer from compact-reader failures alone how much evidence a fully uncompressed layer would retain.
