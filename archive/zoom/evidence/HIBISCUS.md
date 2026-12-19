# Can we turn a small change in confidence into the right answer?

[Plan](../HIBISCUS.md) · [Proof, §1008](../THEORY.md#1008-separating-a-change-in-meaning-from-a-change-in-preference) · [Selection](../results/hibiscus_archive_dev_picks.csv) · [Outcomes](../results/hibiscus_archive_summary.csv) · [Paired comparisons](../results/hibiscus_archive_paired.csv)

**No reliable improvement.** The new reader got both sides of 286 of 1,107 scope changes right. The corresponding selected direct reader got 280 right. The difference was +0.54 percentage points [−0.18, +1.32]. On the main test of getting all versions right, the new reader fell behind at every width.

## What exactly did the training see?

[EDELWEISS](EDELWEISS.md) showed that a model can move in the right direction while still preferring the wrong answer. In training, give the reader a question with up to four versions of its passage. For instance, if two answers are yes and one is no, ask which of the three should be no. The score for this assignment cancels a preference for yes shared by every version. A separate fit then estimates how much to change a yes, no or unknown score from the model's response to the question alone.

During evaluation, answer **one request at a time** using only its own earlier and current displayed words and the outputs of the two adapted readers and the larger model. Never supply the number of yes answers, any other version of the question or an edit identifier. The correction incurs additional inference and supervision. This is a quality experiment using supplied passages.

Five original-passage folds across 1,110 development requests selected a response with ordinary plus half the conditional loss, followed by a question-only preference fit and a response multiplier of two. This approach and the selected direct control each got 352 of the 984 development group and width combinations right. The training algorithm is an application of [conditional multinomial likelihood](https://www.stata.com/manuals/xtxtmlogit.pdf#page=29). The proof in §1008 shows what the objective controls and why offset prediction is necessary. It provides no guarantee of better independent decisions.

## What did a fair comparison change?

Each row counts all 2,057 evaluation groups. The last column compares the selected conditional policy with 108 new controls and all 830 earlier entries, reselecting the best separately for each width in every draw.

| Words | Selected conditional | Selected direct | Earlier best | Best of 938 | Difference in points, paired 95% |
|---|---:|---:|---:|---:|---:|
| 48 | 533 | 538 | 561 | 561 | −1.36 [−2.82, −0.78] |
| 112 | 585 | 595 | 605 | 609 | −1.17 [−2.82, −0.63] |
| 224 | 581 | 586 | 602 | 608 | −1.31 [−2.97, −0.63] |

The mean difference was −1.28 [−2.53, −0.97]. The lower limits adjusted over three widths and the mean were −3.15, −3.17, −3.27 and −2.74. The earlier LAVENDER history rule was the strongest single comparison by mean. It scored 561, 598 and 595, for a mean gap of −0.89 [−2.16, −0.53]. At 112 the strongest new control trained on shuffled groups. At 224 it used independent training. Both retained earlier observations. Selecting the best proposed rule on the answers would produce 564 at 48. This exploratory count cannot replace the frozen 533.

A frozen first answer is a serious control for consistency. The selected conditional policy got every available edit right **through all three widths** on 375 groups. The strongest unchanged-answer control did so on 561. A frozen verdict trivially survives if correct from the start. Report the expanding decisions and their consistency separately. No form of consistency here proves that the underlying excerpts preserve all meaning.

## Did the sign of the evidence improve?

At 224 words the selected conditional reader had a positive relative response on 834 of 1,107 required changes, compared with 831 for the selected direct rule. The difference of +0.27 points [−0.09, +0.70] is small. The 739 unflipped cases include 513 with the intended movement, 216 with a reversed movement and 10 requiring unsupported answers. Flips can also be wrong. On complete groups an oracle preference could in principle solve 1,449. The corresponding direct ceiling was 1,452. This is the same bottleneck after changing the training objective. The shared preference alone does not provide the answer threshold needed for a particular text.

[Group diagnostics](../results/hibiscus_archive_groups.csv) · [All original-edit pairs](../results/hibiscus_archive_edits.csv) · [Paired direction tests](../results/hibiscus_archive_direction.csv) · [Anonymous resampling data](../results/hibiscus_archive_passages.npz)

## What remains uncertain?

Exploratory results on an already studied panel. All 7,240 decisions, 89 unsupported references, 2,057 groups, 1,402 complete quartets and 700 passage clusters are retained. The intervals use 10,000 paired passage draws. All 261 settings were refit, all predictions reproduced in a separate process and the comparisons repeated from the anonymous counts. These numbers use the original batch schedule for identical inputs to the earlier competition. Eleven groups have [nonidentical question-only scores](EDELWEISS.md) across versions. A canonical-input replication is specified separately. Evaluate gains from retaining an earlier view against controls with the same history before attributing them to the proposed training scheme.
