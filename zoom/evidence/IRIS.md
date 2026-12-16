# Can we choose a useful excerpt before knowing the answer?

**Adaptive width helped on ordinary questions. The choice of source dominated the hardest ones.** On SQuAD the field gained 0.65 F1 points against the best fixed mixture using the same mean work. A simpler adaptive method did as well. On the 153 hardest questions the one-read rule scored **13.28** against **42.26** for eight full reads.

[Prior plan](../IRIS.md) · [Derivation](../THEORY.md#695-isolating-the-value-of-resolution-at-one-predicted-source) · [All strategies](../results/iris_summary.csv) · [Mixtures](../results/iris_frontier.csv) · [Uncertainty](../results/iris_paired.csv) · [Rebuild](../REPRODUCE.md#hp-choose-one-excerpt-without-an-answer-key)

## A test without the answer address

For each question we start with the whole collection. We retrieve eight paragraphs and use a fitted predictor with word counts to choose the one most likely to be the correct address. Before buying any replies we decide how many positions of that paragraph to show. The [context field](MARGIN.md) predicts the possible damage from each cut. Give a block of at most 128 questions an average allowance of 120 input tokens. Reading less on one question lets us read more on another. No question gets a second address.

The [sealed choices](../results/iris_actions.csv) cover 27 adaptive decisions on each of three panels. A full integer optimizer verified every primary forecast minimum over 393 blocks across the three allowances. On SQuAD development, at the middle allowance, we made 2,869 purchases at 64 positions, 2,776 at 96, 1,002 at 128 and 3,923 full calls. The bill includes the question and separators. Each adaptive comparison at a given allowance gets the same source choices.

| Collection and reader | Mean tokens | Answer F1 | Right address % | Late F1 | Hard F1 |
|---|---:|---:|---:|---:|---:|
| SQuAD, eight full | 1,492.61 | 83.44 | 88.23 | 58.47 | 42.26 |
| One full at predicted source | 174.71 | 82.61 | 87.95 | 45.75 | 12.68 |
| **Field, cap 120** | **119.85** | **82.51** | **87.95** | **46.77** | **13.28** |
| Deterministic margins | 119.84 | 82.52 | 87.95 | 46.46 | 13.28 |
| Only the answer's location | 119.84 | 82.59 | 87.95 | 46.14 | 12.62 |
| AdversarialQA, eight full | 1,484.03 | 24.98 | 54.23 | 14.66 | 16.12 |
| One full at predicted source | 173.23 | 25.59 | 58.93 | 10.45 | 7.29 |
| **Field, cap 120** | **119.99** | **24.47** | **58.93** | **9.16** | **6.13** |
| Deterministic margins | 119.99 | 24.55 | 58.93 | 9.52 | 6.61 |
| Trees with context fields | 119.99 | 24.77 | 58.93 | 9.40 | 6.65 |

The biggest change on SQuAD is between the eight full reads and the single full read. Going from that single read to a shorter one changed mean F1 by −0.106 [−0.346, +0.103]. The short reader met both overall one-point limits on the observed means on both evaluation sets. Neither set passed the test with lower uncertainty endpoints. Late and hard questions missed the limits by large amounts. Late means the correct address ranked fourth through eighth in retrieval. Hard uses the original cheap locator's ranks. The counts were 440 and 153 of 10,570 on SQuAD, and 234 and 174 of 3,000 on AdversarialQA. A question can be in both groups.

## Was adaptive width worth the work?

Each entry below is the primary field's change in F1 points against a competitor. The fixed alternative can mix 225 choices with complete knowledge of the grades, matching the field's mean token cost. It may change the paragraph ranking and the number of reads. The other adaptive alternative is the best of eight additional forecasts using the same address and budget cap. Each can leave a different number of tokens unspent.

| Collection | Cap | Against best fixed mixture | Against best other adaptive forecast |
|---|---:|---:|---:|
| SQuAD | 96 | +1.081 [0.835, 1.323] | +0.050 [−0.038, 0.109] |
| SQuAD | **120** | **+0.649 [0.437, 0.851]** | −0.081 [−0.273, 0.034] |
| SQuAD | 144 | +0.300 [0.120, 0.446] | +0.016 [−0.129, 0.058] |
| AdversarialQA | 96 | +0.270 [−0.378, 0.753] | −0.121 [−0.670, 0.028] |
| AdversarialQA | **120** | **−0.039 [−0.876, 0.482]** | −0.303 [−0.917, −0.024] |
| AdversarialQA | 144 | −0.102 [−0.702, 0.087] | −0.466 [−0.860, −0.149] |

At the main budget the best SQuAD mixture used one read with 96 positions or 128 positions, the latter with probability 43.11%. On AdversarialQA the mixture chose 96 or full, using full 17.41% of the time. At that budget uncertain versus deterministic margins changed F1 by −0.010 and −0.078 points respectively. Both intervals crossed zero.

We resampled articles together 20,000 times and recomputed the comparisons. The shown intervals are exploratory 95% ranges with fixed training and allocation blocks. Both evaluation sets are familiar. [The archive](../output/iris-totals.npz) contains integer article totals, without source passages. The additional 3,072 design results are in the same files. No GPU service timing or index charge enters these token counts.

**What should a reader do next?** Widening a passage is useful when the missing evidence is just outside its edge. A poor address needs a different choice. The gap on difficult questions calls for a separate decision about *where else to read*.
