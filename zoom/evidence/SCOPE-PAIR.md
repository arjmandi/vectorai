# Did the answer follow the edit?

**No reliable evidence with the book score we used.** On 1,107 questions that required a different answer in the two editions, full attention with our original log-mass scoring rule answered both versions correctly **zero times**. One compact record gave two correct pairs, whether read directly or through a generated field at 33 or 65,537 nodes. When we supplied the two answers and asked only which belonged where, the 33-node reader scored **50.32% [47.45, 53.18]**. Guessing would earn 49.46% under the same treatment of unsupported labels.

[Study plan](../SCOPE-PAIR.md) · [Intervention](../SCOPE-PAIR-READ.md) · [Scoring](../SCOPE-PAIR-GRADE.md) · [Proof](../THEORY.md#1070-how-much-does-an-accurate-response-tell-us-about-a-small-change) · [Reproduce](../REPRODUCE.md#rv-do-the-original-and-compact-operations-respond-to-edits-that-change-an-answer)

## What was in the two books?

We used the human-written negation edits in [CondaQA](https://aclanthology.org/2022.emnlp-main.598/). The two collections are about 81,000 whitespace words each. Each contains the same 700 passage identities in the same order. A coin decided separately for each passage which version went in A. The other went in B. For 14 passages with only one version we gave both collections that version. Each reader saw the **same question** in both cases. We hid the passage location, edit direction, changed words and correct answers during normal reading.

Of 2,057 question groups, 1,568 had both the original and the scope edit with the same question. The other 489 have no such pair and stay in the [full evaluation](CONDA-SPLITS.md). Of 1,568 matched questions, 461 were supposed to keep the same answer and **1,107** were supposed to change. These comprise 938 yes/no reversals, 157 involving an unknown answer and 12 with an unsupported label. The latter always score zero. The collections are not two independent novels. This is a controlled comparison on familiar material.

The writer used separate calibration queries from other books. It stored one set of keys, values and biases for each of 12 heads. Each of seven compact alternatives uses **399,360 bytes per edition**. We ran each with direct calculation, three generated grids and the known velocity at 33 nodes. The compact reader had its own record, question projections, document length, code and shared tables. It had no access to the original passage projections or to their attention matrices.

## Two tests of understanding

To turn the existing book score into a test, append each of the three allowed endings to the question, then compare how well each completed query scores with the record. The score is mean log attention mass per query position and head, adjusted for document length. It is an earlier retrieval score applied to a question with a proposed ending. **This score is not a trained probability that a sentence is true.** A classifier or a decoder using the value vectors could behave differently.

* **Open choice among three labels.** Give the reader each edition separately. Count both answers right only when it selects the correct label in each. Simply changing answers earns nothing.
* **Assignment given two answers.** Tell the evaluator the unordered pair of answers. Give one point when the sum of the two correct scores beats swapping them, half for a tie, and zero otherwise. The plain question has no answer ending and forces a tie on every supported reversal. The resulting neutral score is 547.5/1,107. No query or book label is learned from the test.

| Ordinary strength, 1,107 required changes | Changed answer | Both right | Correct assignments incl. half ties | Assignment rate | Upper bound on both right with constant preferences |
|---|---:|---:|---:|---:|---:|
| Full uncompressed attention | 0 | 0 | 542 | 48.96% | 10 |
| Ordinary compact fit, direct | 1 | 0 | 526 | 47.52% | 11 |
| Derivative fit, direct | 22 | 2 | 569 | 51.40% | 16 |
| Same record, generated 2 | 51 | 2 | 551 | 49.77% | 47 |
| Same record, generated 33 | 19 | 2 | 557 | 50.32% | 19 |
| Same record, generated 65,537 | 19 | 2 | 557 | 50.32% | 19 |
| Same record, known velocity at 33 | 21 | 2 | 566 | 51.13% | 16 |
| Whole-book mean cosine | 5 | 1 | 574 | 51.85% | 14 |
| Nearest-passage cosine | 65 | 3 | 567 | 51.22% | 54 |

[All answer counts](../results/scope_pair_answers.csv) · [Preference limits](../results/scope_pair_limits.csv) · [Paired uncertainty](../results/scope_pair_intervals.csv)

Even the **best** of 35 compact readings at either strength got only two required pairs wholly right. The 33-node reader got one binary pair and one unknown-containing pair. It issued “don't know” 1,565 times among 2,214 individual decisions. On the 461 stable questions it changed seven answers and got both right 71 times. Merely returning the same answer is weak evidence here.

A faulty preference for one label is insufficient to explain the gap. We allowed an evaluator with the answer key to add one constant to every score for a label in both editions. Each pair of labels was allowed to choose its own most favorable difference, ignoring the third label. That generous upper bound is 19 for the 33-node reader. [The derivation](../SCOPE-PAIR-GRADE.md) does not limit a question-dependent decoder or a different use of the vector output.

## What about the scientific signal?

The fixed derivative writer led the ordinary writer by +3.88 points on assignment. Its marginal 95% interval was [+0.52, +7.31]. This was one of six planned tests. The simultaneous limits **[−0.63, +8.46]** include zero. The solver's own effect on that same record was **−1.08 [−4.74, +2.58]**. Relative to guessing on supported reversals, the direct derivative fit scored +1.94 [−0.88, +4.75] and generation at 33 nodes scored +0.86 [−1.99, +3.72]. Increasing the grid to 65,537 added zero points [−0.27, +0.27]. These last three intervals are marginal.

We also took the answer endings away and compared the full vectors returned for the plain question. The true difference between editions was small, **2.29%** of their root mean squared response magnitude on the reversal set. A zero-change forecast would have 100% relative error on that difference.

| Plain question at ordinary strength | Error on absolute responses | Error on the difference | Length of predicted difference as % of true | Cosine of predicted and true differences |
|---|---:|---:|---:|---:|
| Ordinary compact fit | 5.82% | 194.19% | 217.79% | 0.453 |
| Derivative fit | 8.39% | 344.05% | 357.81% | 0.275 |
| Same record, generated 33 | 8.40% | 346.13% | 359.73% | 0.272 |
| Same record, generated 65,537 | 8.41% | 346.53% | 360.14% | 0.272 |
| Unfitted partition, generated 2 | 114.30% | 93.99% | 32.67% | 0.342 |

[Errors on all questions, both strengths and both measurements](../results/scope_pair_energy.csv) · [Primary contrasts](../results/scope_pair_effects.csv)

A positive dot product can coexist with large error. The derivative fit had a positive dot product on all 1,107 changes but greatly exaggerated their size. Even granting it the best common nonnegative multiplier **after** seeing the true differences leaves 96.15% change error. The ordinary fit can reach 89.16% with this help. The [closed-form calculation](../THEORY.md#1070-how-much-does-an-accurate-response-tell-us-about-a-small-change) uses the cosine in the table. The unfitted result illustrates another trap. It had the smallest change error in the compact menu, yet poor absolute responses and only one correct answer pair.

The derivative writer **increased** change error by 149.86 percentage points [147.01, 152.74] on the reversals and by 151.27 [148.65, 153.87] on all 1,568 pairs. Using its 33-node field instead of direct calculation increased error another 2.08 [2.00, 2.17] and 2.07 [2.00, 2.15] respectively. These are simultaneous 95% limits. At doubled query strength the derivative fit improved absolute error on reversals from 34.57% to 24.21%, but increased change error from 159.45% to 173.92%. Query strength, grid density and the information available to the decoder are separate choices.

## Can hundreds of other edits mask the important one?

At evaluation only, we interchanged the question's source passage while keeping every other passage fixed. Averaging the two resulting local changes gives a vector with norm just **4.82% of the norm of the total change** on reversals. The cosine of these two concatenated differences was 0.048. This ratio of norms is not a share of causal variance. The same-background assignment scored 547 and 548 out of 1,107, depending on which background we used. The result warrants testing whether a correct answer actually follows its own passage when swapped.

## Cost, repeatability and scope

* [Projection](../results/scope_pair_encoding.csv) produced 104,822 and 104,688 positions in the editions. The full keys and values used 161,006,592 and 160,800,768 bytes. Relative to these coefficients the compact records are about **403 times smaller**. Keys alone would suffice for the exact mass probe. The cosine controls stored 3,072 or 2,150,400 bytes per edition. All rely on shared query encoding. No cost for preserving the source words is included in these coefficient sizes.
* Initial [encoding](../results/scope_pair_encode_export.csv) took 50.15 s for both books and the prompts. The full [writer search](../results/scope_pair_fit_export.csv) took 254.80 s for 110 candidates per head and edition, including rejected candidates. We verified all [24 groups](../results/scope_pair_fits.csv) by fitting again. Eight training schedules produced seven stored choices by the prior rules. At fixed width and 512 updates the slope and ordinary fits have equal teacher value-product budgets. They have different training costs.
* The [two full calculations](../results/scope_pair_observations.csv) each evaluated 467,586,094,080 original query-key pairs. A compact reading evaluated 1,142,685,696. These counts reuse a dot product for both strengths. The [first timed calculations](../results/scope_pair_observation_time.csv) took 2,380.37 s on full projections, 10.61 s for direct evaluation on the fixed derivative record and 17.05 s with the prepared 33-node table. The second full calculation includes 227.88 s of deliberate suspension on head 4 for a different timing study, in its unadjusted 2,661.47 s. These single-thread clocks overlapped background work. They exclude question preparation and final answers and cannot serve as service timings.
* All 180 inspected rows agreed with physically replacing the source to within $3\times10^{-14}$. Both runs agreed on every individual answer and assignment across 41 methods and two strengths. The largest [per-prompt score difference](../results/scope_pair_replica.csv) was below $4\times10^{-15}$. We used 10,000 paired resamples of 664 contributing source passages. Each resample carries all the questions for that passage. Intervals condition on these two fitted records and collections. They do not measure transfer to other books.
* The reader in [the earlier sentence experiment](LANTANA.md) got 426 required pairs right **with the relevant passages supplied**. That is a different reader with more information. Contrasting its count directly with two would confound retrieval, memory and decoding. The current evidence rejects relying on this scalar score for answers. It leaves the richer vector representation open.
