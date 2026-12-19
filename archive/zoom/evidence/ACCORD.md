# Can we reach one full read without giving up difficult answers?

**The work test passed. Two of four quality tests failed.** On 30,000 questions the primary reader used 28,150 full reads and 29,531 additional small proposals. Its word F1 was 84.58, against **83.09** for the best mixture of fixed depths at equal full work and **85.48** for the original eight-read reference. The absolute loss on questions where the locator initially ranked the right source low was larger than allowed.

[Preselected rule](../ACCORD.md) · [Derivation](../THEORY.md#729-what-can-change-when-the-final-vote-is-separate) · [Previous reader](DIVIDEND.md) · [Rebuild](../REPRODUCE.md)

## Two decisions with opposite effects

The reader asks the small equilibrium model to quote one paragraph. It discounts the value of the other paragraphs when deciding whether to pay for a full search. After a search, a second estimate of which passage contains the answer gets a larger vote. This estimate has seen each purchased reply, but cannot see the earlier locator's proposal. Its score never influences the sequence of purchases.

Here is the complete accounting against the prior primary. “Started” means the new rule searched when the old rule stopped at the proposal. “Stopped” means the reverse. The score columns are sums of changes in question F1 on the zero-to-one scale. Divide by the number of questions in the whole group to get the change in its average.

| Original questions | Count | Full reads before | Full reads now | Change from opening | Change from voting |
|---|---:|---:|---:|---:|---:|
| Neither searched | 6,305 | 0 | 0 | 0 | 0 |
| Started | 257 | 0 | 257 | +17.43 | 0 |
| Stopped | 2,757 | 3,380 | 0 | −147.00 | 0 |
| Both searched | 20,681 | 27,893 | 27,893 | 0 | +54.31 |
| **Total** | **30,000** | **31,273** | **28,150** | **−129.57** | **+54.31** |

The second vote helped overall by **0.181 F1 points [0.090, 0.275]**. On the 480 low-locator questions it **lost 3.62 points [1.65, 5.68]**. The earlier opening bought the true source 338 times and kept it 292 times. With the new opening these fell to 326 and 281. Changing just the vote then cut 281 to **258**. Of the 58 hard questions on which the vote changed the answer, 11 improved and 35 got worse. Of the 32 hard questions where a search was dropped, 11 got worse and none improved. Most of the hard-group loss against the previous decision came after the money had been spent.

[Paired stages](../results/accord_moves.csv) · [Source held and retained](../results/accord_stages.csv) · [Primary minus alternatives](../results/accord_paired.csv) · [Acquisition hashes](../results/accord_actions.csv)

## How we judged the result

Compare all answers with the same original eight-read rule. The limit is a loss of one point for each quality measure. For the work limit use one full read on average. Use the adverse first or 99th percentile from 10,000 paired article resamples within blocks.

| Pooled test | Level | Change | Adverse estimate | Verdict |
|---|---:|---:|---:|---|
| Word F1 | 84.58 | −0.90 | −1.19 | Miss |
| Annotated source | 91.49 | +0.32 | 0.00 | Pass |
| F1 on late retrieval, 1,244 cases | 68.89 | +3.44 | +0.45 | Pass |
| F1 on low locator, 480 cases | 54.11 | −1.34 | −5.58 | Miss |
| Full reads per question | 0.9383 | | 0.9901 | Pass |

A lower second vote met all five **sample means** at the same work with changes of −0.93, +0.24, +4.06 and +0.67 points. Its lower estimates for overall and low-locator F1 still missed. Of 22 adaptive choices, four passed all five sample means on the pooled data and none passed all five uncertainty checks there. The primary had gained 5.62 points for the low-locator group on 3,072 design questions. This reversal makes selecting another winner on a small group particularly risky.

[All metrics](../results/accord_summary.csv) · [Uncertainty](../results/accord_intervals.csv) · [Decisions](../results/accord_decision.csv) · [Article totals](../results/accord_articles.csv.gz)

## The strongest fixed mixture changed too

Give the fixed methods seven new final scores at all eight positive depths and eight rankings. They now have **5,961** entries. For the first comparison allow any independent mixture meeting the four quality limits in the observed means. For the second maximize F1 at the adaptive method's work, dropping the group limits and choosing again on each resample. The two comparisons answer different questions.

| Collection | Primary work | Minimum fixed work at four quality limits | F1 advantage at equal work, 95% interval |
|---|---:|---:|---:|
| Original 1 | 0.9239 | 2.7027 | +1.35 [0.31, 2.25] |
| Original 2 | 0.9805 | 1.9390 | +1.13 [0.64, 2.00] |
| Original 3 | 0.9106 | 1.9357 | +1.99 [0.95, 2.74] |
| **Original pooled** | **0.9383** | **2.2403** | **+1.49 [0.90, 2.01]** |
| SQuAD development | 1.0479 | 1.3869 | +0.48 [0.02, 1.03] |
| AdversarialQA | 2.2337 | 0.8472 | −0.99 [−1.56, −0.53] |

The previous fixed minimum on the original pool was 2.2704. The new fixed optimum includes two new strategies. Because the primary misses a quality mean, dividing 2.2403 by 0.9383 would misstate the equal-quality gain. The comparison at equal work does show a real advantage within this menu and on these questions. AdversarialQA again reverses it. Both transfer sets met all four quality means relative to exhaustive reading. Neither met all four lower estimates.

[Fixed optima](../results/accord_limits.csv) · [Mixtures](../results/accord_shares.csv) · [Best scores at depth](../results/accord_depths.csv) · [Equal work](../results/accord_envelope.csv) · [Exact certificates](../output/accord-fixed.json)

## Extra proposals can absorb a saving

The method spent nothing on full readings for 9,062 questions, bought once for 17,556, and bought more for 3,382. It discarded 20,469 proposals. Pricing each proposal at 5% of a full read yields **0.9876** modeled units per question. That is a saving of 0.0875 [0.0787, 0.0956] against the preceding opening and 0.0852 [0.0760, 0.0939] against the primary [proposal-skipping reader](PLEDGE.md). The break-even prices are 31.26% and 16.95% under equal remaining costs. Against the [earlier no-proposal reader](RESCUE.md), the break-even price is 13.97%.

These are [modeled prices](../results/accord_costs.csv), excluding the second classifier and all differences in shared work. The replay consumed archived responses and did not measure device latency. Familiar benchmark questions and many explored policies make the intervals descriptive. A general speed or state-of-the-art claim would require a timed comparison on unseen material with comparable answer quality.
