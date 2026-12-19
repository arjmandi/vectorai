# Can a larger reader preserve the meaning of a negation?

[Reading plan](../DAISY.md) · [Device check](../DAISY-DEVICE.md) · [Calibration](../DAISY-FIT.md) · [Training on edits](../CLOVER.md) · [Smaller model](BLUEBELL.md) · [Group loss proof](../THEORY.md#941-teaching-a-reader-which-edits-should-change-its-answer)

**The larger reader more than doubled the number of question groups it answered correctly, but ordinary calibration was just as competitive.** With Qwen3 4B and training on differences, an average 23.84% of groups were entirely correct, compared with 10.37% for the earlier small model. The strongest ordinary alternatives on the larger model reached 24.02%. The paired difference was −0.18 points [−1.39, 0.15]. There is no reliable win at any width against that comparison.

## Ask the same question about one passage at a time

Use the same [CondaQA](https://aclanthology.org/2022.emnlp-main.598/) inputs and nested sentence displays as before. Adapt only the mapping from model measurements to answers, using 5,832 training questions and 1,110 development questions. The 7,240 test requests include 89 outside the three-choice vocabulary. Keep them. A group succeeds only if every available version is correct. The 1,402 complete quartets are a separate measurement. The test reader sees no other version. The original source passage is supplied for this experiment. At 224 words every passage fits.

| Words | Correct of 7,240 | All correct of 2,057 groups | Complete quartets of 1,402 | Strongest ordinary, groups | Gap in points, 95% interval |
|---:|---:|---:|---:|---:|---:|
| 48 | 4,350 | 459 | 256 | 464 | −0.24 [−1.80, 0.49] |
| 112 | 4,479 | 510 | 287 | 506 | +0.19 [−1.27, 0.83] |
| 224 | 4,450 | 502 | 287 | 512 | −0.49 [−2.10, 0.05] |

The same 3,633 questions, 304 groups and 151 quartets stayed correct through all three nonempty screens. **805 questions lost an earlier correct answer during expansion.** With the full passage visible, 785 of 1,107 edits that required a change produced no change. The original small reader had 972 such failures. The new reader also changed 183 answers on paraphrases requiring stability. The ordinary development winner had 783 and 192 respectively. Reading more source words does not guarantee the right interpretation.

## How much came from training on changes?

We measured the three response letters at 36 depths with the displayed evidence and separately with the question alone. Both reads count when used. The chosen rule fits a linear classifier to the changes in relative scores over depth and weights within-group differences during training. We used the common [objective](../CLOVER.md) on the training groups only. The comparison below is the mean over the three nonempty widths, with paired 95% intervals from 10,000 resamples of 700 passages. Reselect the best competing policy within each draw and width where applicable.

| Comparison for 23.84% group success | Rival | Paired gap |
|---|---:|---:|
| Same linear features and penalty without group training | 22.85% | +0.99 [0.18, 1.80] |
| Ordinary alternative selected on development | 22.98% | +0.86 [−0.10, 1.80] |
| Best ordinary per width | 24.02% | −0.18 [−1.39, 0.15] |
| Best uncalibrated per width | 19.90% | +3.94 [2.85, 5.06] |

The first result isolates the training loss for one selected setting. It does not settle the primary comparison. A different graph model observed after grading was stronger. We preserve the chosen model and the unfavorable comparison against all other settings.

## Why a raw answer can be misleading

At 224 words the final letter score $s$ chose the unknown response 5,004 times. Subtracting the question-only score $b$ produced 496 unknown outcomes. With the full text visible, $s$, $2s-b$ and $s-b$ got 190, 321 and 440 groups right. The middle rule beat $s$ by 6.37 points [5.04, 7.70] but lost to the stronger raw alternative by 5.79 [4.45, 7.14]. The selected fitted model chose unknown only ten times. This shift in the balance of answers is relevant to the risk of unwarranted confidence. No system here certifies an absence of lost negation.

For scale, [the published CondaQA comparison in Table 1](https://aclanthology.org/2025.naacl-long.413.pdf#page=6) reports 68.3% accuracy and 34.8% group consistency for a negation-adapted RoBERTa-large, and 73.3% and 42.2% for UnifiedQA-v2-3B in earlier work. Our local full-text scores were 61.46% and 24.40%. The local test forces three answer labels and uses a separate scorer. Treat published figures as context. There is no matched state-of-the-art or service-time claim.

## Numerical checks

A square attention mask in the [pilot](../results/daisy_pilot.csv) changed an answer margin by up to 0.883. We kept gathered complete attention paths and checked changes outside the path in [a separate test](../results/daisy_sibling.csv). Across 79 training, 16 development and 99 test blocks, 574 separate calls reproduced the packed scores exactly on the recorded checks. In the test pass, 28,960 requested screens corresponded to 25,109 distinct prompt strings after sharing identical displays within a question. Measurements include a blank exposure. The recorded letter logits were compared before calibration. The underlying model has four-bit weights. These are offline research measurements, with other work running.

[View accounting](../results/daisy_inputs.csv) · [Separate checks](../results/daisy_test_read.csv) · [Development choice](../results/clover_daisy_choice.csv) · [108 methods](../results/clover_daisy_test_summary.csv) · [Paired and simultaneous intervals](../results/clover_daisy_paired.csv) · [Reproduction](../REPRODUCE.md)
