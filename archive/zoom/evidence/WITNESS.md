# Can an unfamiliar collection be read at a guaranteed price?

**We can bound disagreement, at a variable price in work.** On four transfer collections the main policy took 4.25 of eight reads per question on average. Its 1.88-fold saving fell below the goal of halving the work. On one of these four queues, a recorded random sample exceeded the 1% limit. That failure matters when choosing a confidence level.

[Workload](../WITNESS.md) · [Audit plan](../WITNESS-PATH.md) · [Training and choices](../WITNESS-FIT.md) · [Exact proof](../THEORY.md#204-which-agreement-can-a-finite-sample-guarantee) · [Commands](../REPRODUCE.md#bk-paying-for-the-audit)

## What is guaranteed

For a fixed queue of $N$ questions let $r=\lfloor N/100\rfloor$. Freeze the eight candidate replies and the order in which the reader will ask for them, allowing prior answers to affect which comes next. The order must be independent of the audit. Draw $s$ questions uniformly without replacement, finish them and charge for every read. Find the shortest prefix of the inspection plan that would have captured every surveyed winner. Stop the others at that point.

A violation requires that all of the $r+1$ questions whose winners arrive latest escaped the survey. The chance of that event is $\binom{N-r-1}{s}/\binom Ns$. Solve the integer inequality making this at most 5%. Ties, or enough answers already present at the opening, may reduce the actual chance. Every table below uses separate confidence per queue. The original eight-check reader can give consistently wrong answers. The audit never checks human answers. It copies a specified reader.

## From the data to the test

We used [MRQA releases](https://github.com/mrqa/MRQA-Shared-Task-2019) as separate search collections with 224-word windows and stride 160, merging identical stripped questions. The first six transfer tables in this study use new CPU float32 replies. The trained reader may itself have seen related documents. The priority model was fitted to known outcomes in NewsQA, NaturalQuestionsShort, TextbookQA and the SQuAD training panel. A development collection held out in turn selected [one model per display](../output/witness.json). The one-winner rule updates further priorities when a new winner arrives. It does not get to look ahead. Retrieval across a collection and agreement with our own teacher differ from the original MRQA evaluation.

### One fixed winner with a 1% cap

Equal depth sees the same candidate order and faces the same survey. Simple uses the selected fixed response-gap formula. Learned updates priorities when a paid answer changes the winner. The three-address column is a separate task requiring all three placements at once. The means include surveys and all optional purchases. Recorded misses are from one actual seeded selection and are included even when unfavourable.

| Workload | N | Sample | Equal depth | Simple | Learned | Three addresses | Recorded misses / allowed |
|---|---:|---:|---:|---:|---:|---:|---:|
| [DROP](../results/witness_scores_DROP.csv) | 1,260 | 259 | 8.00 | 5.66 | 5.41 | 7.91 | **14 / 12** |
| [DuoRC](../results/witness_scores_DuoRC.ParaphraseRC.csv) | 1,499 | 271 | 8.00 | 5.54 | 5.26 | 7.90 | 4 / 14 |
| [RACE](../results/witness_scores_RACE.csv) | 646 | 224 | 7.99 | 5.81 | 5.64 | 7.95 | 0 / 6 |
| [RelationExtraction](../results/witness_scores_RelationExtraction.csv) | 2,122 | 269 | 7.32 | 2.95 | 2.44 | 7.87 | 10 / 21 |
| [TriviaQA-web](../results/witness_scores_TriviaQA-web.csv) | 7,785 | 292 | 7.94 | 5.60 | 4.99 | 7.77 | 19 / 77 |
| [SearchQA](../results/witness_scores_SearchQA.csv) | 16,979 | 296 | 7.71 | 6.11 | 5.48 | 7.63 | 20 / 169 |
| [SQuAD](../results/witness_scores_test.csv) | 10,570 | 294 | 7.36 | 3.12 | 2.55 | 7.90 | 60 / 105 |
| [AdversarialQA](../results/witness_scores_adv.csv) | 3,000 | 275 | 8.00 | 5.93 | 5.59 | 7.92 | 8 / 30 |

For the first four transfer workloads, question-weighted input fell from 1,462 to 915 reader tokens per request. This gives a 1.60-fold work ratio in tokens. Neither ratio is measured wall time. Eight read costs differ in length, and the feedback model can require nine sequential waves including the survey. The [full preparation](../results/witness_build_DROP.csv) and [larger runs](../results/witness_build_TriviaQA-web.csv) paid to generate the frozen observations. Looking up one of them for replay is cheaper than making a real model call.

**An example of a breach.** At [seed 2694201](../results/witness_replay_DROP.csv) on DROP, the audit paid for 2,072 replies up front. It bought 6,126 in total. The final output had 14 different winning addresses. Before sampling, the [exact probability](../results/witness_draw_DROP.csv) of exceeding 12 was 4.94%. That is consistent with the event occurring. A different seed cannot turn this particular batch into a success. A family guarantee for six deployments splits the risk budget, raising expected cost on DROP from 5.41 to [5.84 reads](../results/witness_risk_DROP.csv).

## What prevents larger gains?

- **Finding a late answer.** With the exact answer key, the cheapest prefix on [the DROP schedule](../results/witness_base_DROP.csv) still required 4.16 calls at 1%. A hypothetical system allowed to know the stopping point separately for each question would need 2.16. Much of the loss persists even without the price of an audit.
- **Buying a broader view.** Matching a single winner at every auxiliary weight from 0 to 2 can cost relatively little extra. Matching the complete three at all those weights takes 7.62 to 7.94 of eight on the selected schedules. The selections for different display types can differ. The exact [rank calculation](../THEORY.md#205-a-continuous-offer-from-finitely-many-exact-comparisons) accounts for ties at crossings.
- **Small service batches.** Separately auditing groups of 128 on [SearchQA](../results/witness_windows_SearchQA.csv) increases work from 5.48 to 7.25 reads. The probability of any group exceeding its individual allowance is about 99.89%. That event is different from the pooled 1% constraint.
- **Trusting a single calibration rule everywhere.** With zero tolerated sampled misses, the mean work on SearchQA was 5.48. Permitting eight sampled misses and increasing the sample reduces it to [4.88](../results/witness_risk_SearchQA.csv). On DROP the analogous change raises the bill to 6.37. These are exploratory policy alternatives. It would be invalid to select the most convenient bound after observing the audit.

The [continuation experiment](CONTINUATION.md) changes the predictor. The [simultaneous slider](SLIDER.md) fixes the predictor and gives one confidence statement for all stopping positions. Neither needs a claim of correctness for unobserved evidence. The [clarifications](../CLARIFICATIONS.md) include a numerical audit of standard errors for nearly constant controls.
