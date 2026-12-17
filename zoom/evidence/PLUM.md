# Can we choose a better quotation without changing the model?

[Choices](../PLUM.md) · [Probability and precision](../THEORY.md#893-decisions-from-the-same-uncertain-quotation) · [Human answer scores](../results/plum_summary.csv) · [Paired uncertainty](../results/plum_paired.csv) · [Rounding experiment](../results/plum_coarse.csv)

**The new word choice saved some calculation. It did not reliably improve the human answers.** Selecting the quotation with the greatest expected word overlap raised the short reader from 81.72 to 81.94 F1. The 95% interval for that difference ran from −0.05 to +0.45 points. The change against choosing by expected position overlap was +0.11 [−0.13, +0.33]. Neither of the two planned tests succeeded.

## What changes between these methods?

Consider a reader unsure between the words “red” and “apple” in the same source, with equal probability on each. Either word alone gives 1/2 expected word F1. If “red apple” is a legal quotation, it gives 2/3. It may have zero probability of being exactly right and still win. A separate distinction arises when the same phrase occurs twice at different positions. Its probability as a phrase can be high even if neither position wins individually.

We chose one paragraph for each of 2,048 questions, then held it fixed across readers and answer rules. It was the annotated paragraph on 91.75% of questions. Within that paragraph, each reader offers its own scores. It can only return a continuous interval of up to 30 original wordpieces beginning and ending at available words. A first set of 2,048 questions fixed the [temperature of each rule](../results/plum_choice.csv). Both sets are from familiar development articles. A separate [experiment](ASH.md) lets the scores change the selection among eight paragraphs.

| Source of the scores | Highest endpoint sum | Most probable word bag | Expected position overlap | Expected word overlap |
|---|---:|---:|---:|---:|
| Small forecast alone | 69.62 | 69.67 | 69.79 | 69.77 |
| Original reader | 85.50 | 85.57 | 85.48 | 85.48 |
| Adapted full reader | 85.22 | 84.95 | 85.22 | 85.31 |
| Quarter with influence and heat | 81.72 | 81.93 | 81.82 | 81.94 |
| Quarter with attention | 79.51 | 79.51 | 79.44 | 79.46 |

For the quarter heat reader the word rule changed 40 addresses, gained human F1 on 21 and lost on 12. The mean answer grew from 2.86 to 2.91 normalized words. Exact match fell from 70.36% to 70.17%. The simpler word bag choice gained 0.21 F1 points [0.02, 0.43] over endpoints. This was an additional comparison in a larger set. Its difference against the word rule was negligible. The main advantage still comes from the reader whose scores we use.

## Increasing numerical resolution

We distribute integer units by rounding cumulative interval probabilities. The reference uses 33,554,432 units. The [exact integer calculation](../native/plum.cpp) accounts for repeated words, normalizations to empty, ties and feasible answers with zero units. It reproduced every original endpoint choice on the four paid readers, in both full development queues. This verifies 16,384 addresses in addition to the small enumeration tests.

With each reader's selected word temperature on the comparison queue, **4,096 units gave the same 10,240 quotations as 33,554,432**. At 64 units there were 18 changes across all five readers. The heat reader had just two changes, one improving and one lowering F1. Its mean absolute probability error in total variation rose from 0.00000016 with the finest law to 0.000321 with 4,096 units and 0.00869 with 64. Resolution alters the distribution much more often than it alters the best decision.

## Timing the exact stopping proof

[Timing plan](../PLUM-TIME.md) · [Five orders](../results/plum_time_check.csv) · [Verified timing summary](../results/plum_time_summary.csv)

The [proof based on length](OLIVE.md) allowed 9,098 of 10,240 decisions to stop immediately after grouping. It preserved every winning address on every run. The ordinary 80% peak test stopped 8,304 times. At the chosen temperatures the refined rule stopped on 1,764 of the 2,048 quarter heat cases.

| From scores to addresses | Early stops | Median ms | Range ms | Preparation in seconds |
|---|---:|---:|---:|---:|
| Original endpoint maximum | — | 215 | 215–221 | 0 |
| Most likely bag | — | 674 | 665–677 | 41.81 |
| Expected position overlap | — | 1,006 | 987–1,029 | 10.12 |
| Full expected word overlap | 0 | 875 | 870–894 | 41.81 |
| First apply 80% | 8,304 | 713 | 706–716 | 41.81 |
| Use the length cap | 8,353 | 715 | 706–718 | 41.81 |
| Use the proposed length | 8,712 | 706 | 701–708 | 41.81 |
| Use all remaining lengths | 9,098 | 700 | 693–705 | 41.81 |

Each repeat started from the same five sets of already computed scores per question. We prepared the index once over all 2,020 passages. The ratio for the last rule against full word overlap was 1.25× with the index ready, 1.004× with preparation included once. The endpoint decoder remained 3.25× faster on prepared data. These timings omit every neural call, retrieval, generation and delivery. A proof that saves most final maximizations has limited value when nearly all the time goes into materializing every possible action and every probability first.
