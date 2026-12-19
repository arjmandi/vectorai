# Did changing the GPU batch change the negation result?

[First discrepancy](EDELWEISS.md) · [Frozen rerun](../EDELWEISS-DEVICE.md) · [Development results](../results/edelweiss_dev_effect.csv) · [Evaluation results](../results/edelweiss_test_effect.csv)

## What did we change?

The original experiment fed the same token sequence into differently padded batches. Scores disagreed within 13 of 2,838 repeated input classes on evaluation. For each of two trained readers we fixed the sequence width to the smallest covering multiple of eight, used batches of 16 and filled short batches with copies of one real row. No tokens, source displays, labels or trained parameters changed. One reconstruction reused old values only when the old shape was already correct. A second computation ran every input again with new neighbors and order.

| Panel | Reader | Input rows | New computations in first pass | Score vectors changed from old schedule | Decisions changed | Discrepancies in independent rerun |
|---|---|---:|---:|---:|---:|---:|
| Development | Ordinary | 4,892 | 586 | 380 | 3 | 0 |
| Development | Joint | 4,892 | 586 | 380 | 1 | 0 |
| Evaluation | Ordinary | 32,160 | 552 | 383 | 3 | 0 |
| Evaluation | Joint | 32,160 | 552 | 383 | 0 | 0 |

Counts use the [input rows in the exported tables](../results/edelweiss_test_ordinary_moves.csv) once per reader. A shared input can serve several displays. Summing the per-display changes would count it repeatedly. See also the [joint reader](../results/edelweiss_test_joint_moves.csv) and [ordinary](../results/edelweiss_test_ordinary_runs.csv) and [joint](../results/edelweiss_test_joint_runs.csv) replay hashes.

## What changed in the result?

**Every group kept its original correctness at 48, 112 and 224 words.** For the two displays and two readers, the new complete counts on all 2,057 groups were identical to the earlier counts. At 48 words the ordinary reader achieved 480 and 478, the joint reader 449 and 447. At 112 the corresponding totals were 491, 485, 450 and 465. At 224 both displays gave 470 for the ordinary reader and 472 for the joint one. The paired differences on these decisions were identically zero for all 10,000 resampled passages. That is a statement about stability of this comparison.

There was a subtle change to what a hypothetical model with an answer key might repair. At 112 words, a shared preference correction could in principle have rescued 724 of 1,107 scope pairs for the joint reader on the earlier displays, down from 725. The difference was −0.090 points [−0.279, 0.000]. Within that panel the new decision count was unchanged. For the question with **no passage**, the ordinary and joint readers had shown one and two theoretically repairable pairs. After correcting the schedule neither had any. The same question without evidence cannot distinguish the two required answers. Use the corrected tables for this diagnostic. The [historical record](EDELWEISS.md) stays intact.

The [separate refit](HIBISCUS-CANONICAL.md) tests the consequence for learning from these scores. The result above covers the specified weights, data and software on this device. Other shapes and implementations can behave differently.
