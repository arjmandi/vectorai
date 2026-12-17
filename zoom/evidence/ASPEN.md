# Can we reuse the context of skipped words?

[Study design](../ASPEN.md) · [Proof of exact joint replay](../THEORY.md#900-treat-an-inactive-word-as-a-boundary-condition-on-a-trajectory) · [All scores](../results/aspen_summary.csv) · [Article comparisons](../results/aspen_paired.csv) · [Storage and work](../results/aspen_resources.csv)

**Precomputed context helped the original reader by 2.24 answer F1 points. A smaller reader already adapted to missing words beat this method by 3.57 points with no such cache.** Keeping all the missing keys and values would cost 5.60 GB for the 2,020 paragraphs in this check. There is no case here for deploying that cache.

## What was restored?

Each of 1,024 development questions came with the annotated paragraph and a highly ranked alternative. Every method chose between the two and returned a quotation of up to 30 wordpieces. Keep all question and special symbols. Let the [earlier forecast](PINE.md) distribute one quarter of the passage work between words that stop after six layers and those that survive twelve. Only surviving words can start or end an answer. These same articles were used to evaluate the selector. They cannot establish generalization to an unseen collection.

In the principal test the original model read the retained words. In each attention layer it also saw the corresponding keys and values of every skipped word from an independent pass over the paragraph. This pass used a fixed starting position of 16 with no question text. We simulated it in batches. The diagnostic aligned version knows where the document will start for each question. Another control already has the full reader's question-specific information and therefore cannot save the cost of the full read.

| Source of missing context at a quarter of passage work | Original F1 | Adapted F1 | Original correct paragraph | Same endpoints as original full model |
|---|---:|---:|---:|---:|
| None | 79.71 | 85.52 | 90.53% | 61.82% |
| Passage, layers 1 to 3 | 80.38 | 85.02 | 91.50% | 63.53% |
| Passage, layers 1 to 6 | 81.44 | 85.74 | 90.53% | 65.87% |
| Passage, layers 1 to 9 | 83.30 | 85.75 | 92.38% | 69.63% |
| **Passage, all twelve** | **81.95** | **84.59** | **91.70%** | **70.56%** |
| Passage, last six | 81.45 | 84.74 | 91.41% | 66.50% |
| All twelve at half weight | 82.76 | 85.73 | 91.70% | 70.31% |
| All twelve at quarter weight | 82.03 | 86.11 | 91.41% | 69.14% |
| Passage aligned to question length | 84.01 | 86.32 | 93.07% | 75.88% |
| True joint messages, first six | 82.11 | 86.27 | 91.02% | 70.21% |
| True joint messages, last six | 86.47 | 87.99 | 94.63% | 75.93% |
| True joint messages, all | 88.17 | 88.97 | 95.70% | 93.41% |
| Full read with restricted endpoints | 88.17 | 88.97 | 95.70% | 93.41% |
| Full read with every endpoint | 89.20 | 89.85 | 96.00% | 100.00% |

The last column counts the original reader's agreement across the 2,048 individual passages. The human score and paragraph choice use one reply per question. With 10,000 paired resamples of the 48 articles, the primary condition gained 2.24 [0.88, 3.60] points over removing context on the original reader. It lost 3.57 [2.28, 4.95] to simply adapting that reader to shorter input. It lost 7.25 [5.66, 8.96] to unrestricted full reading. On the first group the corresponding three original scores were 84.17 with passage context, 82.19 with removal and 85.40 with length alignment. The adapted reader with no stored context scored 87.17 there.

## Why more information can help less

- The position offset alone mattered. Aligning the stored passage to the question length gained 2.06 [0.94, 3.22] points relative to the principal test. Doing this naively needs a cache per offset or fresh computation.
- On the original model, restoring the final six **true** layers was more useful than restoring the first six. The reusable version lacks the evolving question-dependent evidence. Even the full joint reader restricted to returning only the same endpoints scored 88.1749, just under the 88.1971 floor. This is a control for what faithful reproduction can achieve. Another predictor can occasionally improve on its teacher.
- Choosing positions mattered. Using the predicted influence with the original model and twelve-layer cache beat predicted attention with the same counts by 5.84 [4.33, 7.40] points. Using a single mixed ranking throughout the network instead beat the primary selection by 2.19 [0.90, 3.39]. These are secondary comparisons.

## Costs and numerical agreement

The primary live computation needs an estimated 2.61 trillion dense multiply-adds versus 8.14 trillion for the full reader. This is **32.08%**, or 42.17% comparing the padded batches. Completely removing skipped words instead costs 30.47%, or 40.29% with padding. The cache uses 18,432 bytes per source wordpiece across the twelve layers and would supply 4.42 GB of key and value entries in this check. The dense part of preparing the stored states alone would take at least 6.12 trillion multiply-adds. We exclude that pass, selecting positions, data movement and non-matrix operations from the 32.08% figure. None of the simulated options met both quality thresholds and half the work without relying on a new question-specific pass.

Replaying all true joint messages is exact in real arithmetic at surviving positions. Across both readers and five restricted layouts on the second group, 17,794 of 20,480 passages had identical eligible scores in machine arithmetic. **20,473 matched the restricted endpoint decision**. Seven differed. For the primary layout and reader the mean absolute deviation of the eligible logits was 0.000121 with every selected endpoint unchanged. We also [reproduced 24,576 original control decisions](../results/aspen_check_reads.csv). The [checks](../tests/test_aspen.py) and [independent cost and answer verification](../experiments/aspen_grade.py) passed. This is evidence for replaying the right messages, and a reason to measure rounding when a decision is close.
