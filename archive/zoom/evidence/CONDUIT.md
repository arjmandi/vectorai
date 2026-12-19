# Can uncertainty about the words pay for better reading decisions?

**On three familiar queues together, yes.** The new reader averaged exactly one full read and one additional small proposal per question. Its four lower quality estimates all cleared the one-point loss limit. At equal full work, overall F1 beat the best fixed mixture by **0.836 points [0.595, 1.074]**. Meeting the four sample quality limits required **2.221 full reads** for the best mixture of 6,346 fixed choices.

The primary missed the uncertainty requirement on each individual queue and on both transfer collections. AdversarialQA favored the fixed alternatives. A reduction in full passage calls does not establish a twofold reduction in total time. The margin on the pooled quality check is small, and earlier experiments informed the choice of reader.

[Choice before testing](../CONDUIT.md) · [Reader](../JUNCTION.md) · [Fitting](../CONDUIT-FIT.md) · [Prior queue](CAPACITY.md) · [Derivation](../THEORY.md#734-using-a-distribution-of-answer-spans-as-an-uncertainty-measurement)

## What the field changed

A question word and a passage word can influence one another. We kept the [learned one-exchange reader](JUNCTION.md) and its preferred start and end. We scored every other legal span up to 30 tokens at the same address. A trained model uses the spread of these alternatives, their agreement on endpoints and their expected overlap to decide whether the first proposal needs a full read. Subsequent search and the final vote are unchanged.

On the 26,895 original questions with the right initial address, adding 24 distribution measurements to the 90 earlier inputs lowered mean squared error for predicting the shortfall from perfect F1 from 0.09762 to 0.09422. For the benefit of switching to the paid answer, net of harm, it went from 0.09896 to 0.09596. Mean net benefit was still overestimated by 0.82 points. This comparison conditions on a correct address. The policy must make its decision without knowing whether the address is correct.

The primary gained 0.045 F1 points [−0.019, 0.170] over using only the 90 features of the same new proposal. The wider input passed the pooled checks. The narrower one missed with a lower change of −1.037 points. There is still uncertainty about how much the extra features contribute. A secondary average of the two forecasts also passed, with 84.93 F1.

[Proposal capture](../results/conduit_openings.csv) · [Regressions](../results/conduit_fit.csv) · [Forecast errors](../results/conduit_calibration.csv) · [Paired changes](../results/conduit_paired.csv)

## Was the new proposal a better answer or a better reason to read?

| Which reader sets the priorities? | Which one answers at zero full reads? | Word F1 | Small proposals | Full reads |
|---|---|---:|---:|---:|
| Previous | Previous | 84.818 | 30,000 | 30,000 |
| Previous | New | 84.820 | 37,890 | 30,000 |
| New | Previous | 84.901 | 38,420 | 30,000 |
| **New** | **New** | **84.908** | **30,000** | **30,000** |

Each crossed comparison needs a second proposal when no full read is bought. Average over both orders of changing components. The **allocation** contributed +0.0856 points [−0.0005, 0.2037] and the **returned words** +0.0038 [−0.0087, 0.0196]. The paired total was +0.0894 [0.0039, 0.2080]. These are exploratory 95% article intervals. Neither individual contribution has a strictly positive lower endpoint.

Of 30,000 questions, 6,636 stopped in both versions. Just eight of those got a higher word score and ten a lower one. Another 1,254 moved from a proposal to a full read, while 1,784 moved the other way. Among the 20,326 with full reads both times, 480 received different sets of full replies. The improvement came mainly from moving the same number of reads between questions.

[Substitution effects](../results/conduit_effects.csv) · [Changes of decision](../results/conduit_transitions.csv) · [All charges](../results/conduit_actions.csv)

## Four quality checks under a hard budget

The previous queue met the cost requirement but its lower overall F1 change was −1.064 points. The new primary uses one full read per question on average on every queue, including each resample. This holds for any mix of requests. The following quality estimates apply to the observed sample. The original reference reads all eight addresses. A change of exactly −1 point is allowed. The last column gives the first percentile over 10,000 paired article resamples with separate queue reallocation.

| Measure | Primary | Change in points | Lower change |
|---|---:|---:|---:|
| Word F1 | 84.908 | −0.576 | **−0.921** |
| Correct paragraph | 91.463 | +0.287 | −0.062 |
| Word F1 on 1,244 low retrieval ranks | 69.287 | +3.836 | +1.036 |
| Word F1 on 480 low locator ranks | 59.560 | +4.108 | +0.050 |

The reader bought the correct source on 343 of 480 low-locator cases, kept it on 294 and missed it on 186. Its 8,420 zero-read requests financed 3,929 requests with multiple reads. Another 17,651 received one full read. Seventy-nine used all eight. Dropping the allowance to 15/16 improved the lead over the constrained fixed competitor to 1.521 points, but the lower changes on overall F1 and low-locator F1 fell to −1.212 and −1.091. The quality requirement prevents using that larger advantage.

[Decisions](../results/conduit_decision.csv) · [Scores](../results/conduit_summary.csv) · [Intervals](../results/conduit_intervals.csv) · [Source retention](../results/conduit_stages.csv) · [Article sums](../results/conduit_articles.csv.gz)

## Which results travel?

| Panel | Word F1 | F1 lead at one full read [95%] | Minimum fixed work at four means | All four lower checks |
|---|---:|---:|---:|---|
| Original 1 | 84.65 | +0.51 [0.08, 0.94] | 2.668 | No |
| Original 2 | 84.23 | +0.98 [0.57, 1.31] | 1.913 | No |
| Original 3 | 85.84 | +1.01 [0.52, 1.41] | 1.936 | No |
| **Pooled** | **84.91** | **+0.84 [0.59, 1.07]** | **2.221** | **Yes** |
| SQuAD development | 84.21 | +0.33 [−0.18, 0.75] | 1.385 | No |
| AdversarialQA | 22.83 | −3.69 [−4.56, −2.82] | 0.840 | No |

Each equal-work comparison lets the fixed reader optimize F1 afresh on each draw, without the group constraints. The minimum-work column instead requires the four observed quality targets. Its exact mathematical claim applies only to the named menu. A fixed depth can use a learned ordering and a learned final vote. The mixed reader may randomize among those strategies independently of the question. Adding the new proposal to this competition lowered the minimum work on AdversarialQA and left the other five minima unchanged.

[Equal work](../results/conduit_envelope.csv) · [Fixed optima](../results/conduit_limits.csv) · [Active policies](../results/conduit_shares.csv) · [Exact certificates](../output/conduit-fixed.json) · [Rebuild](../REPRODUCE.md)

## What a real service must pay for

Computing 30,000 initial proposals on one CPU thread from prepared tensors took **49.18 seconds**, including 4.80 seconds for the extra span statistics. This does not include preparation. Across the three queues the scheduler made 50, 52 and 52 rounds. Each request used about 173.73 paid tokens on average. The primary would need all additional work to fit into the time saved, including any delays from waiting for a queue and short final rounds. The protected tests used archived model responses. A timer for a different model, batch order or background load cannot be added to them to claim a speed ratio.

The next demanding test is a locked comparison on new questions, with separate measurements of preparation, proposal, full reads and total service time. A correct action budget and an advantage at the same number of reads answer only part of the inference question.

[Round sizes](../results/conduit_rounds.csv) · [Scheduling](../results/conduit_batches.csv) · [Independent replay](../results/conduit_audit.csv) · [Service setup](../results/conduit_service.csv)
