# Can the reader use a difference it can now see?

**Twelve gains and twelve losses canceled out.** On the 48-word screen, exposing new differences helped the grouped reader get 12 more question groups entirely right. Removing previously visible evidence cost 12 correct groups. Counting every group, the new layout scored 447 of 2,057 compared with 449 before. At 112 words it gained 15 groups and at 224 words the input was identical.

[Design](../JONQUIL.md) · [Inference checks](../JONQUIL-READ.md) · [Scoring](../JONQUIL-GRADE.md) · [Exposure result](CATNIP.md) · [Readers](MYRTLE.md)

## Did more evidence improve the answer?

Each of 7,240 CondaQA requests came with a supplied passage. A reader sees one version at a time. It must choose yes, no or unknown. Count a question group as correct only when every available version is correct. Keep 89 unsupported answers as misses, and also score all 1,402 complete quartets. The 10,000 paired draws keep all edits and questions from each of the 700 original passages together. These are familiar test cases, so the comparisons are exploratory.

The frozen primary compares the [group-trained layout](CATNIP.md) to the earlier one with the same joint reader. Brackets give 95% intervals in percentage points. The last column compares the primary with seven equally equipped alternatives, recomputing the leading competitor in each draw.

| Words | Earlier groups | New groups | New correct responses | Change against earlier | Change against best matched |
|---|---:|---:|---:|---:|---:|
| 48 | 449 | 447 | 4,115 | −0.10 [−1.22, +1.02] | −1.60 [−3.55, −0.19] |
| 112 | 450 | 465 | 4,141 | +0.73 [0.00, +1.51] | −1.26 [−3.19, 0.00] |
| 224 | 472 | 472 | 4,130 | 0.00 [0.00, 0.00] | 0.00 [−1.75, 0.00] |

The lower limit at 112 reaches zero and fails the strict test. On average, gains were +0.21 [−0.26, +0.68] against the earlier layout and −0.96 [−2.54, −0.19] against the strongest equally equipped alternatives. Adding 822 earlier options, including the [multi-model ensemble](LAVENDER.md), gives 829 comparisons. Their leaders achieved 561, 605 and 602 groups respectively. The new reader averaged −6.22 [−8.29, −5.08] points against that broader reference, which uses varying amounts of work.

[All eight displays and readers](../results/jonquil_test_summary.csv) · [Paired contrasts](../results/jonquil_test_paired.csv) · [Anonymous passage totals](../results/jonquil_test_passages.npz)

## Where did the gains go?

For each pair whose reference answers differ, check if at least one selected sentence is absent from the other complete version. Every such pair must be distinguished for a group to pass this exposure check. This criterion does not establish that the exact change matters, nor that displays containing only shared sentences are identical. A difference in selection can be an unintended clue. Groups with no required changes satisfy the criterion automatically.

| Width | Difference visible | Groups | Newly correct | Newly wrong | Net |
|---|---|---:|---:|---:|---:|
| 48 | Only on new screen | 121 | 12 | 0 | +12 |
| 48 | Only on old screen | 63 | 0 | 12 | −12 |
| 48 | On both | 1,659 | 47 | 50 | −3 |
| 48 | On neither | 214 | 1 | 0 | +1 |
| 112 | Only on new screen | 23 | 2 | 0 | +2 |
| 112 | Only on old screen | 9 | 0 | 1 | −1 |
| 112 | On both | 2,013 | 37 | 23 | +14 |
| 112 | On neither | 12 | 0 | 0 | 0 |

At 112 words most of the gain occurred where both displays already exposed a difference. At 224 every passage fit, yet 720 of 1,107 scope edits requiring a change got the same answer. On the other hand, 260 of 1,823 paraphrases requiring no change got a different answer. A generic increase in sensitivity could worsen these false changes. The next question is whether the evidence moved the relative score in the right direction before it lost the final vote.

[Exposure crossed with success](../results/jonquil_test_cross.csv) · [Edit pairs](../results/jonquil_test_changes.csv)

## How often did the verdict survive expansion?

There were 300 groups correct at all three nonempty screens against 292 with the same reader under the earlier layout. The change was +0.39 [−0.29, +1.11]. On the ordinary reader the result went from 336 to 334. Of the individual judgments, 630 went from correct to wrong in the first expansion and 201 in the second. A method that keeps the first verdict can avoid some of these reversals at the expense of ignoring relevant new words. Measure both.

## Checks and charges

We evaluated 1,011 additional development inputs and 7,051 test inputs per reader beyond the earlier stored observations, including 1,073,606 new input tokens per reader on test. Every observation was repeated in another process. Padding controls changed no top decision in the sampled checks. The greatest logit discrepancy under repadding was 0.083 across panels. Replaying a subset of prior decisions matched the prior scheduled values. Time on a shared device for these additional inputs cannot support a comparison to a complete service.

[Ordinary reader](../results/jonquil_test_ordinary.csv) · [Joint reader](../results/jonquil_test_joint.csv) · [Prior input reuse](../results/jonquil_test_calls.csv) · [Development results](../results/jonquil_dev_summary.csv)
